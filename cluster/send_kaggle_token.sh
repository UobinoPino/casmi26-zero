#!/usr/bin/env bash
# Run on the laptop (WSL): copy your Kaggle credentials to the cluster without ever printing them.
# It looks where the Kaggle CLI looks, in the CLI's order: KAGGLE_API_TOKEN (a token, or the path of
# a file holding one), ~/.kaggle/access_token(.txt), ~/.kaggle/credentials.json (from `kaggle auth
# login`), kaggle.json in ~/.kaggle or ~/.config/kaggle, and KAGGLE_USERNAME + KAGGLE_KEY. The secret
# travels on ssh's stdin (never on a command line) into the cluster's ~/.kaggle, mode 600.
#   bash cluster/send_kaggle_token.sh [ssh-host]      (default: cluster)
set -euo pipefail
host="${1:-cluster}"
put() {  # stdin -> $host:~/.kaggle/$1 (dir 700, file 600)
  ssh "$host" "umask 077 && mkdir -p ~/.kaggle && chmod 700 ~/.kaggle && cat > ~/.kaggle/$1 && chmod 600 ~/.kaggle/$1 && ls -l ~/.kaggle/$1"
}
k="$HOME/.kaggle"
x="${XDG_CONFIG_HOME:-$HOME/.config}/kaggle"
if [ -n "${KAGGLE_API_TOKEN:-}" ] && [ -f "$KAGGLE_API_TOKEN" ]; then
  src="the file KAGGLE_API_TOKEN names"; put access_token < "$KAGGLE_API_TOKEN"
elif [ -n "${KAGGLE_API_TOKEN:-}" ]; then
  src="KAGGLE_API_TOKEN"; printf '%s\n' "$KAGGLE_API_TOKEN" | put access_token
elif [ -s "$k/access_token" ]; then
  src="$k/access_token"; put access_token < "$k/access_token"
elif [ -s "$k/access_token.txt" ]; then
  src="$k/access_token.txt"; put access_token < "$k/access_token.txt"
elif [ -s "$k/credentials.json" ]; then
  src="$k/credentials.json"; put credentials.json < "$k/credentials.json"
elif [ -s "$k/kaggle.json" ]; then
  src="$k/kaggle.json"; put kaggle.json < "$k/kaggle.json"
elif [ -s "$x/kaggle.json" ]; then
  src="$x/kaggle.json"; put kaggle.json < "$x/kaggle.json"
elif [ -n "${KAGGLE_USERNAME:-}" ] && [ -n "${KAGGLE_KEY:-}" ]; then
  src="KAGGLE_USERNAME + KAGGLE_KEY"
  printf '{"username": "%s", "key": "%s"}\n' "$KAGGLE_USERNAME" "$KAGGLE_KEY" | put kaggle.json
else
  echo "No Kaggle credentials found on this machine. Create a token at kaggle.com -> Settings -> API ->" >&2
  echo "Generate New Token, save it to ~/.kaggle/access_token (chmod 600), then run this again." >&2
  exit 1
fi
echo "Kaggle credentials copied to $host from $src."
