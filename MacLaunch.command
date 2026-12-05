#!/bin/bash
# facts. launcher for macOS (double-click). The work is in run.sh.
bash "$(cd "$(dirname "$0")" && pwd)/run.sh" "$@" || read -p "  Press Enter to exit..."
