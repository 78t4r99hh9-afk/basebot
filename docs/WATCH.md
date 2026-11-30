# Watch-only agent: set up and run (copy-paste, no coding)

**What it does:** watches Base meme-coin pools 24/7, tags each token's regime every 15 minutes,
logs what each strategy *would* do and what the emergency brake *would* say, and tells you on
Telegram. **It places no orders and holds no positions, not even simulated ones.** There is no
wallet and no key anywhere. Profit is not expected or implied.

Why watch-only: Gate 3 found no edge (`docs/gate3-2026-11-30.md`). The holdout is still locked,
so a better idea can be tested properly later, on top of the clean data this agent collects.

---

## 1. Make a Telegram bot (3 minutes, on your phone)
1. In Telegram, open **@BotFather**, send `/newbot`, pick any name and a username ending in `bot`.
2. BotFather replies with a **token** (looks like `123456789:AA...`). Keep that message open.
   **Never paste the token into a chat with anyone, including me.**

## 2. Rent a server (~$6/month)
Any of these, with **Ubuntu 24.04**, the smallest plan (1 vCPU, 1-2 GB RAM) is enough:
DigitalOcean "Basic Droplet" ($6), Vultr "Cloud Compute" ($6), or Hetzner "CX22" (about EUR 4-5).
Choose "SSH key" or "password" login, whichever the site walks you through.

## 3. Make a read-only GitHub token (the code is in your private repo)
GitHub → your picture → **Settings → Developer settings → Personal access tokens → Fine-grained
tokens → Generate new token**. Repository access: **only `basebot`**. Permissions: **Contents:
Read-only**. Expiration: 30 days is fine (only used once). Copy the token.

## 4. Install (copy-paste each line)
On your computer, open a terminal (Mac: Terminal app; Windows: PowerShell) and log in.
Replace `SERVER_IP` with the address the hosting site shows you:
```
ssh root@SERVER_IP
```
Then on the server, paste these two lines:
```
curl -fsSL -H "Authorization: token PASTE_GITHUB_TOKEN_HERE" -o setup-server.sh https://raw.githubusercontent.com/78t4r99hh9-afk/basebot/claude/new-session-jzkzfv/deploy/setup-server.sh
bash setup-server.sh
```
The script will:
- ask for your GitHub username and the token again (to download the code), *(git hides the token as you paste it)*
- ask for your **Telegram bot token** (hidden as you paste it),
- ask you to send `/start` to your bot in Telegram, then finds your chat by itself,
- start the agent as a service that **restarts itself after any crash or reboot**.

Afterwards, clear the GitHub token from the server's shell history: `history -c`.

You should get a Telegram message: *"[basebot WATCH-ONLY] started."* The first start downloads
about 6 months of history: allow **30-60 minutes** before the first regimes arrive.

## 5. Everyday commands (on the server)
| What | Command |
|---|---|
| Is it running? | `systemctl status basebot-watch` |
| Live log | `journalctl -u basebot-watch -f` (Ctrl-C to leave) |
| Current regimes | `cat /opt/basebot/var/watch/health.json` |
| Stop it | `systemctl stop basebot-watch` |
| Start it | `systemctl start basebot-watch` |
| Update to the newest code | `bash setup-server.sh` (keeps your Telegram settings) |

## 6. What arrives on Telegram
| Message | When |
|---|---|
| `URGENT ... data PAUSED` | both price sources stale, or they disagree by more than 3% |
| `... agree again after an N-minute gap` | data recovered (the gap is also logged) |
| `would-be signal: ...` | a strategy's entry rule fired; says whether the brake would allow it |
| `regime A -> B` | a watched token changed regime |
| Morning report | 08:00 Pacific: regimes and why, yesterday's would-be signals, brake status |
| `URGENT ... ticks in a row failed` | the agent keeps failing; check the live log |

Same alert at most once an hour. Logs on the server: `/opt/basebot/var/watch/*.jsonl`.

## Safety notes
- No wallet, no private key, no order code: the tests check that the regime agent cannot import
  the order path at all.
- The Telegram token lives only in `/etc/basebot.env` (readable by root only); it is never
  printed or logged.
- Token names and web text are treated as data and sent as plain text, never as commands.
