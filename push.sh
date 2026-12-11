#!/bin/bash
# Pushes with the GitHub login kept in ~/.config/pww-monitor/github.env (outside this repository).
# The token is handed to git for this one command and is not stored in the git config or the remote URL.
#   ./push.sh origin main:monitor-gui
set -euo pipefail
ENV="$HOME/.config/pww-monitor/github.env"
[ -r "$ENV" ] || { echo "missing $ENV" >&2; exit 1; }
exec git -c credential.helper= \
  -c credential.helper="!f() { . \"$ENV\"; echo \"username=\$GITHUB_USERNAME\"; echo \"password=\$GITHUB_TOKEN\"; }; f" \
  push "$@"
