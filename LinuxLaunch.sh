#!/bin/bash
# facts. launcher for Linux (double-click or terminal). The work is in run.sh; this keeps the window open.
bash "$(cd "$(dirname "$0")" && pwd)/run.sh" "$@"
read -p "  Press Enter to close..."
