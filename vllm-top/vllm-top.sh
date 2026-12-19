#!/usr/bin/env bash
# Startet vllm-top. Per Doppelklick ohne Terminal: oeffnet ein Terminalfenster.
DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
if [ ! -t 1 ]; then
  exec gnome-terminal --title="vllm-top" --geometry=80x28 -- python3 "$DIR/vllm-top.py" "$@"
fi
exec python3 "$DIR/vllm-top.py" "$@"
