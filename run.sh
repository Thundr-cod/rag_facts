#!/bin/bash
# facts. for Mac and Linux: type the path to this file in a terminal, e.g. /Volumes/FACTS/facts/run.sh
# (MacLaunch.command and LinuxLaunch.sh run this for double-click). All logic lives in .system/facts-*.
ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
SYSTEM_DIR="$ROOT_DIR/.system"

if [ "$(uname)" = "Darwin" ]; then
    FACTS="$SYSTEM_DIR/facts-macos"
    # Kill an engine left running by a crashed session (only this drive's, matched by its path).
    pkill -f "^$SYSTEM_DIR/(x86_64/)?llama-server" 2>/dev/null
    # Unsigned files from a download are quarantined by Gatekeeper; clear that and make them runnable.
    xattr -r -d com.apple.quarantine "$SYSTEM_DIR" 2>/dev/null
    chmod -R +x "$SYSTEM_DIR" 2>/dev/null
else
    FACTS="$SYSTEM_DIR/facts-linux"
    pkill -f "^$SYSTEM_DIR/linux/llama-server" 2>/dev/null
    # exFAT drives often lose the executable bit.
    chmod +x "$FACTS" "$SYSTEM_DIR"/linux/llama-* 2>/dev/null
fi

printf "\033]0;facts.\007"
clear
if [ ! -x "$FACTS" ]; then
    echo ""
    echo "  [ERROR] .system/$(basename "$FACTS") is missing. Your drive may be corrupted."
    echo "  Need help? Visit opensourceeverything.io and use the support chat."
    echo "  This build is a fork, kept at github.com/Thundr-cod/rag_facts."
    echo ""
    exit 1
fi
"$FACTS" "$@"
