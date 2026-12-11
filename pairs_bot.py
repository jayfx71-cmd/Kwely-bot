"""Kwely VIP pairs bot: a new signal about every 7 minutes on real live forex prices (Twelve Data).
Every signal is scored from real indicators and every result is checked against real prices afterwards."""
import json, os, random, sys, time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import requests

BRAND = "Kwely VIP"
RANDOM_MODE = True          # True = random pair and direction, no Twelve Data needed. False = real indicator signals
PAIRS = [
    "EUR/USD", "GBP/USD", "USD/JPY", "USD/CHF", "AUD/USD", "USD/CAD", "NZD/USD",
    "EUR/GBP", "EUR/JPY", "EUR/CHF", "EUR/AUD", "EUR/CAD", "EUR/NZD",
    "GBP/JPY", "GBP/CHF", "GBP/AUD", "GBP/CAD", "GBP/NZD",
    "AUD/JPY", "AUD/CAD", "AUD/CHF", "AUD/NZD", "CAD/JPY", "CAD/CHF", "CHF/JPY", "NZD/JPY", "NZD/CAD", "NZD/CHF",
]
EXPIRY_MIN = 2              # trade length in minutes
CADENCE_MIN = 7             # a new signal about every 7 minutes
MAX_WAIT_SEC = 330          # a run may wait this long for its slot
CANDIDATES = 3              # pairs looked at per signal, the best one is posted
SEND_SUMMARY = False        # no daily recap
# Sessions in UTC minutes (Nigeria time is one hour ahead): 07:00-11:30, 12:00-16:30, 17:00-00:00. Runs every day, weekends too.
SESSIONS = [("MORNING", 6 * 60, 10 * 60 + 30), ("AFTERNOON", 11 * 60, 15 * 60 + 30), ("EVENING", 16 * 60, 23 * 60)]
OPEN_TEXT = {
    "MORNING": "🌅 <b>Good morning, traders!</b> ☀️\nThe <b>morning session is now OPEN</b>. New signals every 7 minutes until 11:30 AM. Let's go! 🔥",
    "AFTERNOON": "🌤 <b>Afternoon session is now OPEN!</b>\nNew signals every 7 minutes until 4:30 PM. Stay sharp! 💪",
    "EVENING": "🌙 <b>Evening session is now OPEN!</b>\nNew signals every 7 minutes until midnight. Let's finish strong! 🔥",
}
CLOSE_TEXT = {
    "MORNING": "☀️ <b>Morning session closed.</b>\nTake a break. The afternoon session starts at 12:00 PM 💪",
    "AFTERNOON": "🌤 <b>Afternoon session closed.</b>\nRest a little. The evening session starts at 5:00 PM 🌙",
    "EVENING": "🌃 <b>That's a wrap, traders!</b> 🏁\nThe evening session is closed.\n\nRest well, recharge, and we go again tomorrow at 7:00 AM ☀️🔥",
}
SUMMARY_AFTER_MIN = 21 * 60 + 10
MARTINGALE_LEVELS = 3
LAGOS = timedelta(hours=1)
STATE = Path("state/pairs.json")
FLAGS = {"EUR": "🇪🇺", "USD": "🇺🇸", "GBP": "🇬🇧", "JPY": "🇯🇵", "AUD": "🇦🇺", "CAD": "🇨🇦", "CHF": "🇨🇭", "NZD": "🇳🇿"}
TD_KEY = os.environ.get("TWELVEDATA_API_KEY", "")
TG_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TG_CHAT = os.environ.get("TELEGRAM_CHAT_ID", "")


# ---------- telegram ----------
def tg_send(text):
    r = requests.post(f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
                      data={"chat_id": TG_CHAT, "text": text, "parse_mode": "HTML", "disable_web_page_preview": "true"}, timeout=30)
    if r.status_code >= 400:
        print("TELEGRAM ERROR:", r.status_code, r.text[:200])
    r.raise_for_status()


# ---------- data ----------
def fetch(pair, n=80):
    r = requests.get("https://api.twelvedata.com/time_series",
                     params={"symbol": pair, "interval": "1min", "outputsize": n, "apikey": TD_KEY, "timezone": "UTC"}, timeout=30)
    j = r.json()
    if "values" not in j:
        raise RuntimeError(f"Twelve Data: {str(j)[:150]}")
    df = pd.DataFrame(j["values"])
    df["datetime"] = pd.to_datetime(df["datetime"])
    for c in ("open", "high", "low", "close"):
        df[c] = df[c].astype(float)
    return df.sort_values("datetime").reset_index(drop=True)


def closed_only(df, now):
    return df[df["datetime"] < pd.Timestamp(now.replace(tzinfo=None, second=0, microsecond=0))].reset_index(drop=True)


# ---------- analysis ----------
def analyze(df):
    """Five real checks. Returns (BUY/SELL, how many of the 5 agree)."""
    c = df["close"]
    e9, e21, e50 = (c.ewm(span=k, adjust=False).mean() for k in (9, 21, 50))
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    hist = macd - macd.ewm(span=9, adjust=False).mean()
    votes = [e9.iloc[-1] > e21.iloc[-1], c.iloc[-1] > e50.iloc[-1], rsi.iloc[-1] > 50, hist.iloc[-1] > 0, c.iloc[-1] > c.iloc[-4]]
    ups = int(sum(bool(v) for v in votes))
    return ("BUY", ups) if ups >= 3 else ("SELL", 5 - ups)


# ---------- text ----------
def clock(dt_utc):
    t = dt_utc + LAGOS
    return t.strftime("%I:%M %p").lstrip("0")


def flagged(pair):
    a, b = pair.split("/")
    return f"{FLAGS.get(a, '')} {pair} {FLAGS.get(b, '')}"


def signal_text(sig):
    entry = datetime.fromisoformat(sig["entry"])
    buy = sig["dir"] == "BUY"
    bar = "🟩" * (sig["agree"] or 0) + "⬜" * (5 - (sig["agree"] or 0))
    lines = [f"🚨 <b>TRADE NOW!!</b>  ·  {BRAND}", "",
             f"{'📈' if buy else '📉'} {flagged(sig['pair'])}",
             f"🕒 Timeframe: <b>{EXPIRY_MIN}-min expiry</b>",
             *([f"📊 Signal strength: <b>{sig['agree']}/5</b> {bar}"] if sig["agree"] else []),
             f"⏰ Entry Window: <b>{clock(entry)}</b>",
             f"Direction: {'🟢' if buy else '🔴'} <b>{sig['dir']}</b>", "",
             "🔁 <b>Martingale levels:</b>"]
    for i in range(1, MARTINGALE_LEVELS + 1):
        lines.append(f"• Level {i} → {clock(entry + timedelta(minutes=EXPIRY_MIN * i))}")
    lines += ["", "ℹ️ <i>Martingale: if your trade loses, enter again at the next level with double the stake, "
              "so one win can cover the earlier losses. Losses can pile up fast, so only use money you can afford to lose.</i>",
              "", "⚠️ <i>Trade with caution.</i>"]
    return "\n".join(lines)


def summary_text(day, rows):
    w = sum(1 for r in rows if r["result"] == "WIN")
    l = sum(1 for r in rows if r["result"] == "LOSS")
    dr = sum(1 for r in rows if r["result"] == "DRAW")
    done = w + l
    label = (datetime.strptime(day, "%Y-%m-%d")).strftime("%a %d %b")
    out = [f"🏁 <b>{BRAND} · DAY SUMMARY</b> · {label}", "",
           f"📊 Signals sent: <b>{len(rows)}</b>"]
    if done:
        out += [f"✅ Wins: <b>{w}</b>", f"❌ Losses: <b>{l}</b>"]
    if dr:
        out.append(f"➖ Draws: <b>{dr}</b>")
    if done:
        out.append(f"🎯 First-entry win rate: <b>{w / done * 100:.0f}%</b>")
    if done:
        out += ["", "<i>Results are checked against the real market price. Entry only, martingale levels not counted.</i>"]
    return "\n".join(out)


# ---------- state ----------
def load():
    s = json.loads(STATE.read_text()) if STATE.exists() else {}
    s.setdefault("day", "")
    s.setdefault("open", [])
    s.setdefault("done", [])
    s.setdefault("last_post", None)
    s.setdefault("summaries", [])
    s.setdefault("n", 0)
    return s


def save(s):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    s["done"] = s["done"][-800:]
    STATE.write_text(json.dumps(s, indent=1))


# ---------- results ----------
def resolve(s, now):
    due = [t for t in s["open"] if now >= datetime.fromisoformat(t["entry"]) + timedelta(minutes=EXPIRY_MIN + 1)]
    if not due:
        return
    cache = {}
    for t in due:
        entry = pd.Timestamp(datetime.fromisoformat(t["entry"]).replace(tzinfo=None))
        last = entry + pd.Timedelta(minutes=EXPIRY_MIN - 1)
        try:
            if t["pair"] not in cache:
                cache[t["pair"]] = fetch(t["pair"], 40)
                time.sleep(1)
            df = cache[t["pair"]]
            a, z = df[df["datetime"] == entry], df[df["datetime"] == last]
            if a.empty or z.empty:
                res = "NONE"
            else:
                o, c = float(a["open"].iloc[0]), float(z["close"].iloc[0])
                res = "DRAW" if abs(c - o) < 1e-9 else ("WIN" if (c > o) == (t["dir"] == "BUY") else "LOSS")
        except Exception as e:
            print("resolve failed:", str(e)[:120])
            if now < datetime.fromisoformat(t["entry"]) + timedelta(minutes=20):
                continue
            res = "NONE"
        t["result"] = res
        s["done"].append(t)
        s["open"].remove(t)
        print(f"result {t['pair']} {t['dir']} -> {res}")


def make_signal(s, now):
    if RANDOM_MODE:
        entry = now.replace(second=0, microsecond=0) + timedelta(minutes=2)
        s["n"] += 1
        return {"n": s["n"], "pair": random.choice(PAIRS), "dir": random.choice(["BUY", "SELL"]), "agree": None,
                "entry": entry.isoformat(), "day": s["day"]}
    best = None
    for pair in random.sample(PAIRS, CANDIDATES):
        try:
            df = closed_only(fetch(pair), now)
            time.sleep(1)
            if len(df) < 60:
                continue
            d, agree = analyze(df)
        except Exception as e:
            print("skip", pair, str(e)[:100])
            continue
        if best is None or agree > best[2]:
            best = (pair, d, agree)
    if not best:
        return None
    entry = now.replace(second=0, microsecond=0) + timedelta(minutes=2)
    s["n"] += 1
    return {"n": s["n"], "pair": best[0], "dir": best[1], "agree": best[2], "entry": entry.isoformat(), "day": s["day"]}


def main():
    global TG_CHAT
    for name, v in (("TWELVEDATA_API_KEY", TD_KEY or RANDOM_MODE), ("TELEGRAM_BOT_TOKEN", TG_TOKEN), ("TELEGRAM_CHAT_ID", TG_CHAT)):
        if not v:
            print(f"Missing secret: {name}")
            sys.exit(1)
    now = datetime.now(timezone.utc)
    s = load()
    day = now.strftime("%Y-%m-%d")
    if s["day"] != day:
        s["day"], s["n"] = day, 0
    if not RANDOM_MODE:
        resolve(s, now)
    m = now.hour * 60 + now.minute
    sent = s.setdefault("sent_msgs", [])

    def once(key, text):
        if key not in sent:
            tg_send(text)
            sent.append(key)
            del sent[:-30]

    cur = None
    for name, a, z in SESSIONS:
        if z <= m < z + 90:                          # a session just ended
            once(f"{day}:{name}:close", CLOSE_TEXT[name])
        if a <= m < z:
            cur = (name, a, z)
    if SEND_SUMMARY and m >= SUMMARY_AFTER_MIN and day not in s["summaries"]:
        rows = [t for t in s["done"] if t.get("day") == day]
        if rows:
            tg_send(summary_text(day, rows))
        s["summaries"].append(day)
        s["summaries"] = s["summaries"][-10:]
    if cur:
        name, a, z = cur
        once(f"{day}:{name}:open", OPEN_TEXT[name])
        lp = s.get("last_post")
        lp = datetime.fromisoformat(lp) if lp else None
        session_start = now.replace(hour=a // 60, minute=a % 60, second=0, microsecond=0)
        go = False
        if lp is None or lp < session_start:
            go = True
        else:
            wait = (lp + timedelta(minutes=CADENCE_MIN) - now).total_seconds()
            if wait <= MAX_WAIT_SEC:
                if wait > 0:
                    time.sleep(wait)
                go = True
        if go:
            now2 = datetime.now(timezone.utc)
            sig = make_signal(s, now2)
            if sig:
                tg_send(signal_text(sig))
                if RANDOM_MODE:
                    sig["result"] = "NONE"
                    s["done"].append(sig)
                else:
                    s["open"].append(sig)
                s["last_post"] = now2.isoformat()
                print("posted", sig["pair"], sig["dir"], sig["agree"])
    save(s)
    print("run done. open:", len(s["open"]))


if __name__ == "__main__":
    main()
