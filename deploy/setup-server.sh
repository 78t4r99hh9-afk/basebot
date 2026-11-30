#!/usr/bin/env bash
# One-time setup of the watch-only agent on a fresh Ubuntu 24.04 server. Run as root:
#   bash setup-server.sh
# Safe to run again (it updates the code and restarts the service).
# It asks for your Telegram bot token without showing it, and never prints it.
set -euo pipefail

REPO="https://github.com/78t4r99hh9-afk/basebot.git"
BRANCH="claude/new-session-jzkzfv"
DIR=/opt/basebot

echo "== 1/6 system packages"
apt-get update -qq
apt-get install -y -qq git python3 python3-venv curl >/dev/null

echo "== 2/6 service user"
id basebot >/dev/null 2>&1 || useradd --system --create-home --shell /usr/sbin/nologin basebot

echo "== 3/6 code (public repo: no login needed)"
if [ ! -d "$DIR/.git" ]; then
  git clone --branch "$BRANCH" "$REPO" "$DIR"
else
  # update as the service user so git never sees mixed ownership
  chown -R basebot:basebot "$DIR"
  sudo -u basebot git -C "$DIR" fetch -q origin "$BRANCH"
  sudo -u basebot git -C "$DIR" checkout -q "$BRANCH"
  sudo -u basebot git -C "$DIR" reset -q --hard "origin/$BRANCH"
fi
git -C "$DIR" config --unset credential.helper 2>/dev/null || true
mkdir -p "$DIR/var"
chown -R basebot:basebot "$DIR"

echo "== 4/6 Python environment"
sudo -u basebot python3 -m venv "$DIR/.venv"
sudo -u basebot "$DIR/.venv/bin/pip" install -q --upgrade pip
sudo -u basebot "$DIR/.venv/bin/pip" install -q -e "$DIR"

echo "== 5/6 Telegram"
if [ ! -s /etc/basebot.env ]; then
  while true; do
    echo
    echo ">>> Paste your Telegram bot token now, then press Enter."
    echo "    (It stays INVISIBLE while you paste. That is normal: paste once, press Enter.)"
    read -r -s TOKEN; echo
    TOKEN=$(printf '%s' "$TOKEN" | tr -d '[:space:]')
    if [ -z "$TOKEN" ]; then echo "Nothing was pasted. Let's try again."; continue; fi
    NAME=$(curl -s "https://api.telegram.org/bot${TOKEN}/getMe" | python3 -c '
import sys, json
try:
    d = json.load(sys.stdin)
    print(d["result"]["username"] if d.get("ok") else "")
except Exception:
    print("")')
    if [ -n "$NAME" ]; then echo "Token accepted: your bot is @$NAME"; break; fi
    echo "Telegram did not accept that (${#TOKEN} characters received). Copy the token again from BotFather and paste it."
  done
  echo
  echo ">>> Now open Telegram, open @$NAME, and send it: /start"
  echo "    Waiting for it (up to 5 minutes)..."
  CHAT=""
  for _ in $(seq 1 60); do
    CHAT=$(curl -s "https://api.telegram.org/bot${TOKEN}/getUpdates" | python3 -c '
import sys, json
try:
    for u in reversed(json.load(sys.stdin).get("result", [])):
        m = u.get("message") or u.get("my_chat_member")
        if m:
            print(m["chat"]["id"]); break
except Exception:
    pass')
    [ -n "$CHAT" ] && break
    sleep 5
  done
  if [ -z "$CHAT" ]; then
    echo "No /start arrived. Send /start to @$NAME and run this script again."; exit 1
  fi
  umask 077
  printf 'TELEGRAM_BOT_TOKEN=%s\nTELEGRAM_CHAT_ID=%s\n' "$TOKEN" "$CHAT" > /etc/basebot.env
  chown root:root /etc/basebot.env && chmod 600 /etc/basebot.env
  curl -s -o /dev/null "https://api.telegram.org/bot${TOKEN}/sendMessage" \
    --data-urlencode "chat_id=${CHAT}" --data-urlencode "text=basebot server connected. Starting the watch-only agent..."
  unset TOKEN
  echo "Connected. Check Telegram: you should have a message from @$NAME."
else
  echo "/etc/basebot.env already exists: keeping it."
fi

echo "== 6/6 service (restarts itself after any crash or reboot)"
cp "$DIR/deploy/basebot-watch.service" /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now basebot-watch
systemctl restart basebot-watch
sleep 3
systemctl --no-pager --lines=5 status basebot-watch || true
echo
echo "Done. You should get a Telegram message saying the agent started."
echo "The first start downloads ~6 months of history: allow 30-60 minutes before regimes appear."
