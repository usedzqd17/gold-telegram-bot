import os
import json
import requests
import yfinance as yf
import pandas as pd



# =====================================
# CONFIGURATION
# =====================================

SYMBOL = "GC=F"
INTERVAL = "1m"

MIN_SCORE = 4
ATR_MULTIPLIER = 1.5
RISK_REWARD = 1.5

# Yahoo diffuse le COMEX avec du retard : ne pas descendre ce seuil trop bas
MAX_DATA_AGE_MINUTES = 45

STATE_FILE = "state.json"


# =====================================
# TELEGRAM
# =====================================



def test_telegram():

    message = (
        "🟢 TEST GOLD BOT\n\n"
        "✅ Connexion GitHub réussie\n"
        "✅ Connexion Telegram réussie\n"
        "🥇 GOLD XAUUSD\n"
        "⏱ Surveillance prévue : 5 minutes\n\n"
        "Ton bot est prêt pour les prochains tests !"
    )

    send_telegram(message)
    print("Notification Telegram envoyée !")



def send_telegram(message):
    token = os.environ["TELEGRAM_TOKEN"]
    chat_id = os.environ["TELEGRAM_CHAT_ID"]

    response = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={"chat_id": chat_id, "text": message},
        timeout=20
    )

    # Ne pas afficher l'URL en cas d'erreur : elle contient le token
    if not response.ok:
        raise RuntimeError(
            f"Telegram a refuse le message ({response.status_code}) : {response.text}"
        )


# =====================================
# MEMOIRE ANTI-DOUBLONS
# =====================================

def load_state():
    try:
        with open(STATE_FILE, "r") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f)


# =====================================
# RECUPERATION DES DONNEES
# =====================================

def get_market_data():

    df = yf.download(
        SYMBOL,
        period="5d",
        interval=INTERVAL,
        auto_adjust=False,
        progress=False,
        threads=False
    )

    if df.empty:
        raise RuntimeError("Aucune donnee recue de Yahoo Finance")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Open", "High", "Low", "Close"]].dropna()

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")

    # Exclure les bougies encore en formation
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=2)
    df = df[df.index <= cutoff]

    if len(df) < 220:
        raise RuntimeError("Pas assez de bougies pour analyser le marche")

    return df


def is_stale(df):
    age = pd.Timestamp.now(tz="UTC") - df.index[-1]
    return age > pd.Timedelta(minutes=MAX_DATA_AGE_MINUTES)


# =====================================
# INDICATEURS
# =====================================

def calculate_indicators(df):

    df = df.copy()
    close = df["Close"]
    high = df["High"]
    low = df["Low"]

    df["EMA50"] = close.ewm(span=50, adjust=False).mean()
    df["EMA200"] = close.ewm(span=200, adjust=False).mean()

    # RSI 14
    delta = close.diff()
    avg_gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    avg_loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, float("nan"))
    df["RSI"] = 100 - (100 / (1 + rs))

    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_SIGNAL"] = df["MACD"].ewm(span=9, adjust=False).mean()

    # ATR 14
    previous_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - previous_close).abs(), (low - previous_close).abs()],
        axis=1
    ).max(axis=1)
    df["ATR"] = tr.ewm(alpha=1/14, adjust=False).mean()

    # Cassures Price Action
    df["PREV_HIGH"] = high.shift(1).rolling(10).max()
    df["PREV_LOW"] = low.shift(1).rolling(10).min()

    return df.dropna()


# =====================================
# ANALYSE DES SIGNAUX
# =====================================

def score_row(row):

    buy = sum([
        row["EMA50"] > row["EMA200"],
        row["RSI"] > 50,
        row["MACD"] > row["MACD_SIGNAL"],
        row["Close"] > row["PREV_HIGH"],
        row["Close"] > row["Open"]
    ])

    sell = sum([
        row["EMA50"] < row["EMA200"],
        row["RSI"] < 50,
        row["MACD"] < row["MACD_SIGNAL"],
        row["Close"] < row["PREV_LOW"],
        row["Close"] < row["Open"]
    ])

    return int(buy), int(sell)


def analyze_new_bars(df, state):

    last_processed = state.get("last_processed", "")
    signals = []

    # Au premier lancement, analyser les 5 dernieres bougies
    start = max(1, len(df) - 5) if not last_processed else 1

    for i in range(start, len(df)):

        if last_processed and df.index[i] <= pd.Timestamp(last_processed):
            continue

        current = df.iloc[i]
        buy, sell = score_row(current)
        prev_buy, prev_sell = score_row(df.iloc[i - 1])

        if buy >= MIN_SCORE and prev_buy < MIN_SCORE:
            signals.append(("BUY", current, buy))

        elif sell >= MIN_SCORE and prev_sell < MIN_SCORE:
            signals.append(("SELL", current, sell))

    return signals, df.index[-1].isoformat()


# =====================================
# GENERATION DU SIGNAL
# =====================================

def create_signal(direction, row, score):

    entry = float(row["Close"])
    atr = float(row["ATR"])

    if atr <= 0:
        return None

    sign = 1 if direction == "BUY" else -1
    sl = entry - sign * atr * ATR_MULTIPLIER
    tp = entry + sign * atr * ATR_MULTIPLIER * RISK_REWARD
    emoji = "\U0001F7E2" if direction == "BUY" else "\U0001F534"

    age = int((pd.Timestamp.now(tz="UTC") - row.name).total_seconds() // 60)
    timestamp = row.name.strftime("%Y-%m-%d %H:%M UTC")

    return (
        f"{emoji} GOLD {direction}\n\n"
        f"Instrument : {SYMBOL} (Gold Futures)\n"
        f"Timeframe : M1\n"
        f"Bougie : {timestamp} (il y a {age} min)\n\n"
        f"Entree : {entry:.2f}\n"
        f"Stop Loss : {sl:.2f}\n"
        f"Take Profit : {tp:.2f}\n\n"
        f"Score : {score}/5\n"
        f"Risk/Reward : 1:{RISK_REWARD}\n\n"
        f"Donnees differees : verifier le prix actuel. Signal non teste."
    )


# =====================================
# PROGRAMME PRINCIPAL
# =====================================

def main():

    print("Demarrage du Gold Bot")

    df = get_market_data()

    # Marche ferme ou flux en retard : sortir sans erreur
    if is_stale(df):
        print(f"Donnees trop anciennes (derniere bougie : {df.index[-1]}).")
        return

    df = calculate_indicators(df)
    state = load_state()

    signals, latest_processed = analyze_new_bars(df, state)

    # Envoyer uniquement le signal le plus recent
    message = create_signal(*signals[-1]) if signals else None

    if message:
        send_telegram(message)
        print("Signal envoye :", message)
    else:
        print("Aucun nouveau signal.")

    state["last_processed"] = latest_processed
    save_state(state)


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    test_telegram()
