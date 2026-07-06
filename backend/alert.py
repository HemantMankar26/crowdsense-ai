"""
alert.py
--------
FREE mobile alert system — NO paid APIs needed.

CHANNELS SUPPORTED (all free):
  1. Telegram Bot  — instant message on phone, 100% free
  2. ntfy.sh       — push notification on Android/iOS, 100% free
                     Install app: https://ntfy.sh  (free, open-source)
  3. Discord       — webhook to a Discord channel (free)

HOW TO SETUP TELEGRAM (Free):
  1. Open Telegram, search @BotFather
  2. Send /newbot, get BOT_TOKEN
  3. Send any message to your bot
  4. Visit: https://api.telegram.org/bot<TOKEN>/getUpdates
  5. Copy your chat_id
  6. Put both in .env

HOW TO SETUP ntfy.sh (Free push notification on phone):
  1. Install ntfy app on Android/iOS from Play Store / App Store
  2. Subscribe to a topic name of your choice (e.g. "crowdsense_alert_xyz123")
  3. Put that topic name in NTFY_TOPIC in .env
  4. Done — you'll get push notifications instantly for free!

HOW TO SETUP Discord (Free):
  1. In Discord channel → Edit Channel → Integrations → Webhooks → New
  2. Copy webhook URL into DISCORD_WEBHOOK_URL in .env
"""

import os
import time
import threading
import requests
from dotenv import load_dotenv

load_dotenv()

# ── Telegram ────────────────────────────────────────────────────
TELEGRAM_TOKEN  = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHATID = os.getenv("TELEGRAM_CHAT_ID",   "")

# ── ntfy.sh (FREE push notification — best free WhatsApp alternative) ──
NTFY_TOPIC = os.getenv("NTFY_TOPIC", "crowdsense_alerts")   # change to unique name

# ── Discord webhook ─────────────────────────────────────────────
DISCORD_WEBHOOK = os.getenv("DISCORD_WEBHOOK_URL", "")

# ── Rate limiting ───────────────────────────────────────────────
ALERT_GAP = 10   # seconds between repeated alerts
_last: dict[str, float] = {}
_lock = threading.Lock()


def _throttle(key: str) -> bool:
    """Returns True if enough time has passed since last alert on this key."""
    now = time.time()
    with _lock:
        if now - _last.get(key, 0) >= ALERT_GAP:
            _last[key] = now
            return True
    return False


# ── Individual senders ──────────────────────────────────────────

def _telegram(text: str, priority: str = "normal") -> bool:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHATID:
        return False
    if not _throttle("telegram"):
        return False
    try:
        emoji = "🚨" if priority == "critical" else "⚠️"
        requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            data={"chat_id": TELEGRAM_CHATID, "text": f"{emoji} {text}",
                  "parse_mode": "HTML"},
            timeout=3
        )
        print(f"[Alert] ✓ Telegram sent")
        return True
    except Exception as e:
        print(f"[Alert] Telegram error: {e}")
        return False


def _ntfy(text: str, title: str = "CrowdSense Alert", priority: str = "normal") -> bool:
    """
    ntfy.sh — FREE push notification to Android/iOS.
    No account needed. Just install the app and subscribe to your topic.
    """
    if not _throttle("ntfy"):
        return False
    try:
        ntfy_priority = "urgent" if priority == "critical" else "high"
        requests.post(
            f"https://ntfy.sh/{NTFY_TOPIC}",
            data=text.encode("utf-8"),
            headers={
                "Title":    title,
                "Priority": ntfy_priority,
                "Tags":     "warning,crowd" if priority == "critical" else "eyes,crowd"
            },
            timeout=3
        )
        print(f"[Alert] ✓ ntfy.sh push sent → topic: {NTFY_TOPIC}")
        return True
    except Exception as e:
        print(f"[Alert] ntfy error: {e}")
        return False


def _discord(text: str, level: str = "WARNING") -> bool:
    if not DISCORD_WEBHOOK:
        return False
    if not _throttle("discord"):
        return False
    try:
        color = 0xFF0000 if level == "CRITICAL" else 0xFF9800
        requests.post(
            DISCORD_WEBHOOK,
            json={"embeds": [{"title": f"CrowdSense {level}", "description": text,
                              "color": color}]},
            timeout=3
        )
        print(f"[Alert] ✓ Discord sent")
        return True
    except Exception as e:
        print(f"[Alert] Discord error: {e}")
        return False


# ── Public API ──────────────────────────────────────────────────

def send_alert(message: str, level: str = "WARNING",
               channels: list[str] | None = None):
    """
    Send alert on all configured channels.

    level: "WARNING" | "CRITICAL"
    channels: list of "telegram", "ntfy", "discord"
               if None → sends on all configured channels
    """
    priority = "critical" if level == "CRITICAL" else "normal"

    if channels is None:
        channels = ["telegram", "ntfy", "discord"]

    def _fire():
        for ch in channels:
            if ch == "telegram":
                _telegram(message, priority)
            elif ch == "ntfy":
                _ntfy(message, title=f"CrowdSense {level}", priority=priority)
            elif ch == "discord":
                _discord(message, level)

    threading.Thread(target=_fire, daemon=True).start()
