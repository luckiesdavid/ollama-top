#!/usr/bin/env python3
"""llm-top: ein Terminal-Monitor für Ollama und vLLM.

Beispiele:
    python3 llm-top.py
    python3 llm-top.py --backend ollama
    python3 llm-top.py --backend vllm --url http://127.0.0.1:8000
    python3 llm-top.py --backend vllm --once
    python3 llm-top.py switch ollama
    python3 llm-top.py switch vllm
"""
import argparse
import os
import select
import subprocess
import sys
import termios
import time
import tty
import urllib.request

import llm_top_ollama as ollama
import llm_top_vllm as vllm


POLL_INTERVAL = 0.5
OLLAMA_URL = "http://127.0.0.1:11434"
SWITCH_DIR = os.environ.get(
    "LLM_TOP_SWITCH_DIR", os.path.expanduser("~/projects/vllm"))
SWITCH_SCRIPTS = {"ollama": "run_ollama", "vllm": "run_vllm"}
SWITCH_KEYS = {
    "o": "ollama", "O": "ollama", "\x0f": "ollama",  # Strg+O
    "v": "vllm", "V": "vllm", "\x16": "vllm",  # Strg+V
}
QUIT_KEYS = {"q", "Q"}


class SwitchRequest:
    """Internes Signal: Der Monitor soll zu einem anderen Backend wechseln."""

    def __init__(self, target):
        self.target = target


class TerminalInput:
    """Tastatureingabe ohne Enter; die Original-Einstellungen werden wiederhergestellt."""

    def __init__(self):
        self.fd = None
        self.original = None

    def __enter__(self):
        try:
            if not sys.stdin.isatty():
                return self
            self.fd = sys.stdin.fileno()
            self.original = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
            # Strg+O und Strg+V nicht als Terminal-Sonderfunktionen behandeln.
            attrs = termios.tcgetattr(self.fd)
            attrs[0] &= ~(termios.IXON | getattr(termios, "IEXTEN", 0))
            termios.tcsetattr(self.fd, termios.TCSADRAIN, attrs)
        except (OSError, ValueError, termios.error):
            self.close()
        return self

    def close(self):
        if self.fd is not None and self.original is not None:
            try:
                termios.tcsetattr(self.fd, termios.TCSADRAIN, self.original)
            except (OSError, termios.error):
                pass
        self.fd = None
        self.original = None


def read_key(timeout=0):
    """Einen Tastendruck ohne Blockieren lesen; None bedeutet keine Eingabe."""
    try:
        if not sys.stdin.isatty():
            if timeout:
                time.sleep(timeout)
            return None
        fd = sys.stdin.fileno()
        ready, _, _ = select.select([fd], [], [], timeout)
        if not ready:
            return None
        return os.read(fd, 1).decode("ascii", "ignore") or None
    except (OSError, ValueError):
        if timeout:
            time.sleep(timeout)
        return None


def key_action(key):
    """Taste in eine Monitoraktion übersetzen."""
    if key in QUIT_KEYS:
        return "quit"
    return SWITCH_KEYS.get(key)


def switch_backend(name):
    """Den vorhandenen Backend-Wechsel ausführen und auf dessen Ergebnis warten."""
    script = os.path.join(SWITCH_DIR, SWITCH_SCRIPTS[name])
    if not os.path.isfile(script) or not os.access(script, os.X_OK):
        raise RuntimeError(f"Wechsel-Skript nicht ausführbar: {script}")
    print(
        f"Backendwechsel zu {name}: der andere Server wird dabei gestoppt. "
        "Das Skript wartet auf die Bereitschaft."
    )
    try:
        result = subprocess.run([script], check=False)
    except OSError as error:
        raise RuntimeError(f"Wechsel-Skript konnte nicht gestartet werden: {error}") from error
    if result.returncode:
        raise RuntimeError(
            f"Backendwechsel zu {name} fehlgeschlagen (Exit {result.returncode})."
        )
    return 0


def vllm_reachable(url):
    """Prüfen, ob die vLLM-Metrics-Schnittstelle erreichbar ist."""
    headers = {}
    api_key = os.environ.get("VLLM_API_KEY")
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    request = urllib.request.Request(url.rstrip("/") + "/metrics", headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=0.7) as response:
            return 200 <= response.status < 400
    except Exception:
        return False


def ollama_reachable():
    """Ollama über API oder laufende llama-server-Prozesse erkennen."""
    try:
        with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=0.7):
            return True
    except Exception:
        pass
    try:
        result = subprocess.run(
            ["pgrep", "-a", "llama-server"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        return result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def detect_backend(url):
    """Eindeutiges Backend erkennen; bei Mehrdeutigkeit nicht raten."""
    vllm_found = vllm_reachable(url)
    ollama_found = ollama_reachable()
    if vllm_found and ollama_found:
        raise RuntimeError(
            "Ollama und vLLM sind beide erreichbar. Bitte --backend ollama "
            "oder --backend vllm angeben."
        )
    if vllm_found:
        return "vllm"
    if ollama_found:
        return "ollama"
    raise RuntimeError(
        "Kein erreichbares Ollama- oder vLLM-Backend gefunden. "
        "Backend ausdrücklich mit --backend ollama oder --backend vllm wählen."
    )


def make_backend(name, url):
    if name == "ollama":
        return ollama.OllamaBackend()
    if name == "vllm":
        return vllm.VllmBackend(url)
    raise ValueError(f"unbekanntes Backend: {name}")


def run(backend, once=False, interactive=None, notice=None):
    """Einen Backend-Lebenszyklus mit Tastensteuerung ausführen.

    Ein Wechselkey beendet nur die aktuelle Backend-Ansicht und gibt ein
    SwitchRequest zurück. Der aufrufende Monitor führt danach das Wechsel-Skript
    aus, nachdem Terminal und Backend-Lebenszyklus sauber beendet wurden.
    """
    if interactive is None:
        try:
            interactive = not once and sys.stdin.isatty()
        except (OSError, ValueError):
            interactive = False
    backend.notice = notice
    terminal = TerminalInput() if interactive else None
    try:
        if terminal is not None:
            terminal.__enter__()
        try:
            backend.start()
        except Exception as error:
            print(f"llm-top: {error}", file=sys.stderr)
            return 1

        sys.stdout.write("\033[?25l\033[2J")
        while True:
            backend.poll()
            backend.render()
            if once:
                return 1 if backend.failed else 0
            key = read_key(POLL_INTERVAL) if interactive else None
            if not interactive:
                time.sleep(POLL_INTERVAL)
            action = key_action(key)
            if action == "quit":
                return 0
            if action and action != backend.name:
                return SwitchRequest(action)
    except KeyboardInterrupt:
        return 0
    except Exception as error:
        sys.stdout.write(f"\nllm-top: {error}\n")
        return 1
    finally:
        try:
            try:
                backend.close()
            except Exception:
                # Die Terminalbereinigung ist wichtiger als ein Cleanup-Fehler.
                pass
        finally:
            if terminal is not None:
                terminal.close()
            sys.stdout.write("\033[?25h\n")
            sys.stdout.flush()


def run_monitor(name, url, once=False):
    """Monitor behalten und bei Tastendruck den tatsächlichen Backend-Wechsel ausführen."""
    notice = None
    while True:
        backend = make_backend(name, url)
        result = run(backend, once=once, notice=notice)
        if not isinstance(result, SwitchRequest):
            return result

        # Das Wechsel-Skript braucht ein normales Terminal für sudo und eigene
        # Statusmeldungen. run() hat die Tastatur bereits wiederhergestellt.
        sys.stdout.write("\033[2J\033[H")
        sys.stdout.flush()
        try:
            switch_backend(result.target)
        except RuntimeError as error:
            # Die bisherige Ansicht weiter anzeigen und den Fehler sichtbar machen.
            notice = f"Wechsel zu {result.target} fehlgeschlagen: {error}"
        else:
            name = result.target
            notice = f"Backend {name} aktiv"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", nargs="?", choices=("switch",),
        help="Backend tatsächlich umschalten: switch ollama|vllm",
    )
    parser.add_argument(
        "target", nargs="?", choices=("ollama", "vllm"),
        help="Ziel des Backend-Wechsels",
    )
    parser.add_argument(
        "--switch", dest="switch_option", choices=("ollama", "vllm"),
        metavar="BACKEND", help="Backend umschalten (Alias für switch BACKEND)",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "ollama", "vllm"),
        default=os.environ.get("LLM_TOP_BACKEND", "auto"),
        help="Backend auswählen oder automatisch erkennen (Standard: auto)",
    )
    parser.add_argument(
        "--url",
        default=vllm.DEFAULT_URL,
        help="vLLM-API-Basis-URL (oder VLLM_URL)",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="einmal abfragen, anzeigen und beenden",
    )
    args = parser.parse_args(argv)
    target = args.switch_option
    if args.action == "switch":
        if target is not None or args.target is None:
            parser.error("switch benötigt genau ein Ziel: ollama oder vllm")
        target = args.target
    elif args.target is not None:
        parser.error("Das Ziel ist nur mit dem switch-Befehl erlaubt.")
    if target is not None:
        if args.once:
            parser.error("--once ist bei einem Backendwechsel nicht erlaubt.")
        try:
            return switch_backend(target)
        except RuntimeError as error:
            parser.exit(1, f"llm-top: {error}\n")
    try:
        name = detect_backend(args.url) if args.backend == "auto" else args.backend
    except (RuntimeError, ValueError) as error:
        parser.exit(1, f"llm-top: {error}\n")
    return run_monitor(name, args.url, once=args.once)


if __name__ == "__main__":
    sys.exit(main())
