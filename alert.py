"""
alert.py
--------
Sends alerts via Telegram and/or WhatsApp (Twilio).
Reads credentials from .env file — never hardcode them.

Usage:
    from alert import send_alert
    send_alert("High crowd detected!", channels=["telegram", "whatsapp"])
"""

import os
import time
import requests
from dotenv import load_dotenv

load_dotenv()

# ── Credentials from .env ─────────────────────────────────
BOT_TOKEN   = os.getenv("TELEGRAM_BOT_TOKEN", "")
CHAT_ID     = os.getenv("TELEGRAM_CHAT_ID",   "")
TWILIO_SID  = os.getenv("TWILIO_SID",         "")
TWILIO_TOK  = os.getenv("TWILIO_TOKEN",        "")
TWILIO_FROM = os.getenv("TWILIO_FROM",  "whatsapp:+14155238886")
TWILIO_TO   = os.getenv("TWILIO_TO",    "whatsapp:+91XXXXXXXXXX")

# ── Rate limiting (prevent alert flood) ───────────────────
ALERT_GAP_SECONDS = 30
_last_sent: dict[str, float] = {}


def _rate_ok(channel: str) -> bool:
    now = time.time()
    if now - _last_sent.get(channel, 0) >= ALERT_GAP_SECONDS:
        _last_sent[channel] = now
        return True
    return False


# ── Telegram ──────────────────────────────────────────────
def send_telegram(text: str) -> bool:
    if not BOT_TOKEN or not CHAT_ID:
        print("[Alert] Telegram not configured (check .env)")
        return False
    if not _rate_ok("telegram"):
        return False
    try:
        url  = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
        resp = requests.post(url, data={"chat_id": CHAT_ID, "text": text}, timeout=6)
        resp.raise_for_status()
        print(f"[Alert] Telegram ✓ — {text[:50]}")
        return True
    except Exception as e:
        print(f"[Alert] Telegram error: {e}")
        return False


# ── WhatsApp via Twilio ───────────────────────────────────
def send_whatsapp(text: str) -> bool:
    if not TWILIO_SID or not TWILIO_TOK:
        print("[Alert] WhatsApp not configured (check .env)")
        return False
    if not _rate_ok("whatsapp"):
        return False
    try:
        from twilio.rest import Client
        client = Client(TWILIO_SID, TWILIO_TOK)
        client.messages.create(body=text, from_=TWILIO_FROM, to=TWILIO_TO)
        print(f"[Alert] WhatsApp ✓ — {text[:50]}")
        return True
    except Exception as e:
        print(f"[Alert] WhatsApp error: {e}")
        return False


# ── Unified sender ────────────────────────────────────────
def send_alert(text: str, channels: list = None):
    """
    Send alert on specified channels.
    channels = ["telegram"] or ["whatsapp"] or ["telegram", "whatsapp"]
    """
    if channels is None:
        channels = ["telegram"]
    for ch in channels:
        if ch == "telegram":
            send_telegram(text)
        elif ch == "whatsapp":
            send_whatsapp(text)
