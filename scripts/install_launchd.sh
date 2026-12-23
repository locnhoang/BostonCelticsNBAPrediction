#!/usr/bin/env bash
# Install (or reinstall) the local update jobs: the full daily update (10:30) and the player-props
# run (17:00). Usage: scripts/install_launchd.sh
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$HOME/Library/LaunchAgents"
for job in update props; do
  TARGET="$HOME/Library/LaunchAgents/com.celtics.$job.plist"
  sed -e "s|__REPO__|$REPO|g" -e "s|__HOME__|$HOME|g" \
    "$REPO/scripts/com.celtics.$job.plist.template" > "$TARGET"
  launchctl unload "$TARGET" 2>/dev/null || true
  launchctl load "$TARGET"
  echo "Installed $TARGET"
done
echo "Full update daily at 10:30 (log ~/Library/Logs/celtics-update.log);"
echo "props update daily at 17:00 (log ~/Library/Logs/celtics-props.log)."
