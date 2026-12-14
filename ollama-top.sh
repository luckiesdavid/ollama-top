#!/usr/bin/env bash
# Startet ollama-top. Per Doppelklick ohne Terminal: öffnet selbst ein Terminalfenster.
DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
if [ ! -t 1 ]; then
  exec gnome-terminal --title="ollama-top" --geometry=66x26 -- python3 "$DIR/ollama-top.py"
fi
exec python3 "$DIR/ollama-top.py"
