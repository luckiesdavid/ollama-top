#!/usr/bin/env python3
"""Gemeinsame Anzeige- und Formatierungsfunktionen für llm-top.

Die beiden Backends liefern unterschiedliche Metriken. Diese Modul enthält nur
Code, der für beide Ansichten gleich ist: Systemwerte, Modellnamen, Preise und
Terminalformatierungen.
"""
import fcntl
import os
import re
import subprocess
import time


# Referenzpreise in EUR pro eine Million Tokens (Input, Output).
# Die bisherigen USD-Werte wurden mit dem aus dem Preis-Screenshot ersichtlichen
# Kurs 1 USD = 0,85 EUR umgerechnet. Mistral 5 Nano steht direkt in EUR.
USD_TO_EUR = 0.85
_USD_PRICES = {
    "qwen4:35b-a3b": (0.06, 0.36),
    "qwen3.8:27b": (0.50, 3.00),
    "qwen3-coder-next": (0.12, 0.80),
    "laguna-s-2.1": (0.09, 0.18),
    "inkling-2-mini": (0.15, 0.50),
    "bienenelfe-1.1": (0.41, 0.78),
    "gpt-oss:120b": (0.15, 0.60),
    "nemotron-3.5-super:120b": (0.20, 0.50),
    "mistral-small-4": (0.15, 0.60),
    "devstral-small-2": (0.10, 0.30),
    "deepseek-r1:32b": (0.29, 0.29),
    "qwen2.5-coder:0.5b": (0.10, 0.10),
}
PRICES = {
    key: tuple(value * USD_TO_EUR for value in prices)
    for key, prices in _USD_PRICES.items()
}
# Mistral 5 Nano / NemoChonk Nano, EUR pro eine Million Tokens.
PRICES["nemochonk-nano"] = (0.08925, 0.255)
CACHED_PRICES = {"nemochonk-nano": 0.010625}

DIM, BOLD, GRN, YEL, CYN, RED, RST = (
    "\033[2m", "\033[1m", "\033[32m", "\033[33m", "\033[36m",
    "\033[31m", "\033[0m",
)
# Nach jedem Farb-Reset wieder dimmen, damit helle Standardtexte zurücktreten.
DIM_RST = "\033[0m\033[2m"
# Dunkelgrau bleibt auf verschiedenen Terminals gleichmäßiger gedimmt als DIM.
HINT = "\033[90m"


def subdued_frame(lines):
    """Dimme einen kompletten Frame und entferne helle Fettdruck-Hervorhebungen."""
    return [
        DIM + line.replace(BOLD, DIM).replace(RST, DIM_RST)
        for line in lines
    ]


def control_hint():
    """Kompakten, dunkelgrau gehaltenen Hinweis mit beiden Combos liefern."""
    return f"{HINT}Strg+O=Ollama  Strg+V=vLLM{RST}"


def base_name(name):
    """Hugging-Face-Namen auf den eigentlichen Modellnamen reduzieren."""
    match = re.match(
        r"^(?:hf\.co|huggingface\.co)/[^/]+/(.+?)(?:-GGUF)?(?::.*)?$",
        name,
        re.I,
    )
    return match.group(1) if match else name


def short(name):
    """Einen Modellnamen für eine schmale Terminalspalte verkürzen."""
    base, _, tag = base_name(name).partition(":")
    tag = "" if tag == "latest" else tag.split("-")[0]
    parts = base.split("-")
    for length in range(len(parts), 0, -1):
        candidate = "-".join(parts[:length]) + (":" + tag if tag else "")
        if len(candidate) <= 13:
            return candidate
    return candidate[:13]


def price_of(name):
    """Den hinterlegten Preis für einen Modellnamen Präfix finden."""
    normalized = base_name(name).lower()
    for key, prices in PRICES.items():
        if normalized.startswith(key.lower()):
            return prices
    return None


def cached_price_of(name):
    """Den Preis für gecachte Input-Tokens, falls hinterlegt."""
    normalized = base_name(name).lower()
    for key, price in CACHED_PRICES.items():
        if normalized.startswith(key.lower()):
            return price
    return None


def token_cost(prompt, generation, prices, cached_price=None, cached_prompt=0):
    """API-Gegenwert in EUR für Tokenzahlen oder Token-Raten berechnen.

    ``cached_prompt`` ist ein Teil von ``prompt``. Fehlt eine Cache-Metrik,
    wird sie als null behandelt. Bei vorhandenen gecachten Tokens ohne
    hinterlegten Cache-Preis ist der Wert unbekannt und wird nicht geschätzt.
    """
    if prices is None or prompt is None or generation is None:
        return None
    cached_prompt = max(0, min(prompt, cached_prompt or 0))
    if cached_prompt and cached_price is None:
        return None
    cached_price = prices[0] if cached_price is None else cached_price
    return (
        (prompt - cached_prompt) * prices[0]
        + cached_prompt * cached_price
        + generation * prices[1]
    ) / 1000000


def ram():
    """((benutzter RAM in GB), (gesamter RAM in GB))."""
    values = {}
    with open("/proc/meminfo") as handle:
        for line in handle:
            key, value = line.split(":", 1)
            values[key] = int(value.split()[0])
    return (
        (values["MemTotal"] - values["MemAvailable"]) / 1048576,
        values["MemTotal"] / 1048576,
    )


_gpu = {"time": 0.0, "value": None}


def gpu():
    """GPU-Temperatur, Auslastung, Leistung und Takt über nvidia-smi lesen."""
    if time.time() - _gpu["time"] > 2:
        _gpu["time"] = time.time()
        try:
            output = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=temperature.gpu,utilization.gpu,power.draw,clocks.sm",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=True,
            ).stdout
            values = []
            for item in output.splitlines()[0].split(","):
                try:
                    values.append(float(item.strip()))
                except ValueError:
                    values.append(None)
            _gpu["value"] = values
        except (OSError, subprocess.SubprocessError, IndexError):
            _gpu["value"] = None
    return _gpu["value"]


_net = {
    "time": 0.0,
    "previous": {},
    "rx": 0.0,
    "tx": 0.0,
    "interface": None,
    "speed": -1,
}


def _default_iface():
    try:
        output = subprocess.run(
            ["ip", "route", "show", "default"],
            capture_output=True,
            text=True,
            timeout=3,
        ).stdout
        match = re.search(r"\bdev (\S+)", output)
        return match.group(1) if match else None
    except (OSError, subprocess.SubprocessError):
        return None


def net():
    """Geglättete Rx-/Tx-Rate des Defaultroute-Interfaces liefern."""
    now = time.time()
    try:
        current = {}
        with open("/proc/net/dev") as handle:
            next(handle)
            next(handle)
            for line in handle:
                name, rest = line.split(":", 1)
                values = rest.split()
                current[name.strip()] = (int(values[0]), int(values[8]))
    except (OSError, StopIteration, ValueError, IndexError):
        return None
    if _net["interface"] not in current:
        default = _default_iface()
        _net["interface"] = (
            default if default in current else max(
                (name for name in current if name != "lo"),
                key=lambda name: sum(current[name]),
                default=None,
            )
        )
        _net["rx"] = _net["tx"] = 0.0
        if _net["interface"]:
            try:
                with open(f"/sys/class/net/{_net['interface']}/speed") as handle:
                    _net["speed"] = int(handle.read().strip())
            except (OSError, ValueError):
                _net["speed"] = -1
    interface = _net["interface"]
    if not interface:
        return None
    dt = now - _net["time"]
    if dt > 0 and interface in _net["previous"]:
        old_rx, old_tx = _net["previous"][interface]
        rx, tx = current[interface]
        alpha = dt / (dt + 4.0)
        _net["rx"] = (
            _net["rx"] * (1 - alpha) + max(0, rx - old_rx) / dt * alpha
            if rx >= old_rx else 0.0
        )
        _net["tx"] = (
            _net["tx"] * (1 - alpha) + max(0, tx - old_tx) / dt * alpha
            if tx >= old_tx else 0.0
        )
    _net["previous"] = current
    _net["time"] = now
    return interface, _net["rx"], _net["tx"], _net["speed"]


def byte_rate(value):
    """Eine Byte-Rate lesbar formatieren."""
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.0f} {unit}/s" if unit == "B" else f"{value:.1f} {unit}/s"
        value /= 1024.0


# Der Ollama-Originalcode verwendet diesen Namen; beide Bezeichnungen sind gleich.
rate_fmt = byte_rate


def tok(value):
    """Tokenzahlen kompakt formatieren."""
    value = int(round(value))
    if value >= 1000000:
        return f"{value / 1000000:.1f}M"
    if value >= 1000:
        return f"{value / 1000:.0f}k"
    return str(value)


def bar(percent, width=10):
    """Einen farblich nutzbaren Fortschrittsbalken ohne ANSI Codes erzeugen."""
    filled = int(round(max(0, min(1, percent)) * width))
    return "█" * filled + "░" * (width - filled)


def eur(value):
    """Einen Eurobetrag kompakt formatieren."""
    return f"{value:.4f}€" if value < 1 else f"{value:.2f}€"


_service_status = {"time": 0.0, "value": None}


def _wechsel_lock_active():
    """Prüfen, ob eines der vLLM-Startskripte den Modellwechsel sperrt."""
    path = os.path.expanduser("~/vllm/.wechsel.lock")
    if not os.path.exists(path):
        return False
    try:
        with open(path, "r+") as handle:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        return False
    return False


def ollama_service_status():
    """Ollama-Sperre oder pausierten Ollama-Betrieb durch vLLM anzeigen."""
    now = time.monotonic()
    if now - _service_status["time"] < 5:
        return _service_status["value"]
    _service_status["time"] = now
    status = None
    if _wechsel_lock_active():
        status = "Ollama-Sperre aktiv · Modellwechsel läuft"
    else:
        try:
            ollama_active = subprocess.run(
                ["systemctl", "is-active", "--quiet", "ollama"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
            ).returncode == 0
            if not ollama_active:
                containers = subprocess.run(
                    ["docker", "ps", "--format", "{{.Names}}"],
                    capture_output=True,
                    text=True,
                    timeout=3,
                ).stdout.splitlines()
                if {"vllm", "nemochonk"}.intersection(containers):
                    status = "Ollama pausiert · vLLM-Container aktiv"
        except (OSError, subprocess.SubprocessError):
            pass
    _service_status["value"] = status
    return status


def system_header(title, model_gb=None):
    """Die gemeinsame Kopfzeile mit Uhrzeit, RAM, Netz und GPU erzeugen."""
    lines = [f"{BOLD}{title}{RST}  {DIM}{time.strftime('%H:%M:%S')}{RST}"]
    try:
        used, total = ram()
        percent = used / total
        color = GRN if percent < 0.75 else YEL if percent < 0.9 else RED
        model_text = (
            f"  {DIM}Modelle {model_gb:.0f} GB{RST}"
            if model_gb is not None else ""
        )
        lines.append(
            f"RAM {color}{bar(percent, 16)}{RST} "
            f"{used:5.1f}/{total:.0f} GB {percent * 100:3.0f}%{model_text}"
        )
    except (OSError, KeyError, ValueError, ZeroDivisionError):
        pass
    network = net()
    if network:
        _, rx, tx, _ = network
        lines.append(
            f"NET {CYN}↓ {byte_rate(rx)}{RST}  {CYN}↑ {byte_rate(tx)}{RST}"
        )
    gpu_values = gpu()
    if gpu_values:
        temperature, utilization, power, mhz = gpu_values
        temp_color = (
            GRN if (temperature or 0) < 70
            else YEL if (temperature or 0) < 85 else RED
        )
        lines.append(
            f"GPU {temp_color}"
            f"{f'{temperature:.0f} °C' if temperature is not None else '– °C':>6}{RST}  "
            f"Last {f'{utilization:.0f}' if utilization is not None else '–':>3} %  "
            f"{f'{power:.0f}' if power is not None else '–':>4} W  "
            f"{f'{mhz:.0f}' if mhz is not None else '–':>5} MHz"
        )
    status = ollama_service_status()
    if status:
        lines.append(f"{YEL}{status}{RST}")
    return lines
