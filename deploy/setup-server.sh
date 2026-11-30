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

echo "== 3/6 code (private repo: GitHub asks for your username, then a read-only token as password)"
if [ ! -d "$DIR/.git" ]; then
  git clone --branch "$BRANCH" "$REPO" "$DIR"
else
  git -C "$DIR" fetch origin "$BRANCH" && git -C "$DIR" checkout -q "$BRANCH" \
    && git -C "$DIR" pull -q --ff-only origin "$BRANCH"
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
  read -r -s -p "Paste your Telegram bot token (hidden), then Enter: " TOKEN; echo
  echo "Now open Telegram, find your bot, and send it the message: /start"
  read -r -p "Press Enter once you have sent /start ... " _
  CHAT=$(curl -s "https://api.telegram.org/bot${TOKEN}/getUpdates" \
    | python3 -c 'import sys,json; r=json.load(sys.stdin).get("result",[]); print(r[-1]["message"]["chat"]["id"] if r else "")')
  if [ -z "$CHAT" ]; then
    echo "Could not find your chat. Send /start to the bot and run this script again."; exit 1
  fi
  umask 077
  printf 'TELEGRAM_BOT_TOKEN=%s\nTELEGRAM_CHAT_ID=%s\n' "$TOKEN" "$CHAT" > /etc/basebot.env
  chown root:root /etc/basebot.env && chmod 600 /etc/basebot.env
  unset TOKEN
  echo "Saved to /etc/basebot.env (readable by root only)."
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
