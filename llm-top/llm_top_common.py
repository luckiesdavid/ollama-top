#!/usr/bin/env python3
"""Gemeinsame Anzeige- und Formatierungsfunktionen für llm-top.

Die beiden Backends liefern unterschiedliche Metriken. Diese Modul enthält nur
Code, der für beide Ansichten gleich ist: Systemwerte, Modellnamen, Preise und
Terminalformatierungen.
"""
import datetime as dt
import fcntl
import json
import os
import re
import subprocess
import tempfile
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
# Dunkelgrau nur für die URL-/Backend-Zeile und den Switch-Hinweis.
HINT = "\033[90m"


def control_hint():
    """Kompakten, dunkelgrau gehaltenen Hinweis mit beiden Combos liefern."""
    return f"{HINT}Strg+O=Ollama  Strg+V=vLLM{RST}"


def base_name(name):
    """Hugging-Face- und Ollama-Registry-Namen vereinfachen."""
    registry = re.match(
        r"^registry\.ollama\.ai/(?:[^/]+/)*(.+)$", name, re.I
    )
    if registry:
        name = registry.group(1)
    match = re.match(
        r"^(?:hf\.co|huggingface\.co)/[^/]+/(.+?)(?:-GGUF)?(?::.*)?$",
        name,
        re.I,
    )
    return match.group(1) if match else name


def _price_names(name):
    """Mögliche Schlüssel ohne Registry- beziehungsweise Namespace-Präfix."""
    normalized = base_name(name).lower()
    return normalized, normalized.rsplit("/", 1)[-1]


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
    for normalized in _price_names(name):
        for key, prices in PRICES.items():
            if normalized.startswith(key.lower()):
                return prices
    return None


def cached_price_of(name):
    """Den Preis für gecachte Input-Tokens, falls hinterlegt."""
    for normalized in _price_names(name):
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
    cached_prompt = cached_prompt or 0
    if cached_prompt < 0 or cached_prompt > prompt:
        return None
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


USAGE_KEYS = ("n", "in", "out", "eur", "unpriced", "unknown", "incomplete")


def empty_usage():
    """Leere Zähler für eine fragt-, modell- oder zeitraumbezogene Auswertung."""
    return {key: 0.0 if key == "eur" else 0 for key in USAGE_KEYS}


def add_usage(target, source):
    """Alle Zähler einer Quelle zu einer Zielsumme addieren."""
    for key in USAGE_KEYS:
        target[key] = target.get(key, 0) + source.get(key, 0)
    return target


def state_path(name):
    """Pfad für eine kleine, nicht sensible llm-top-Historie im XDG-State."""
    root = os.environ.get(
        "LLM_TOP_STATE_DIR", os.path.expanduser("~/.local/state/llm-top")
    )
    return os.path.join(root, name + ".json")


def load_state(name):
    """Einen zuvor gespeicherten Statistikstand lesen; beschädigte Daten ignorieren."""
    try:
        with open(state_path(name), encoding="utf-8") as handle:
            value = json.load(handle)
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def save_state(name, value):
    """Statistik atomar speichern, damit ein Neustart kein JSON-Teilstand übernimmt."""
    path = state_path(name)
    directory = os.path.dirname(path)
    os.makedirs(directory, mode=0o700, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=directory, prefix=".llm-top-",
            delete=False,
        ) as handle:
            temporary = handle.name
            json.dump(value, handle, ensure_ascii=False, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def boot_time():
    """Unix-Zeitstempel des aktuellen Systemstarts, falls lesbar."""
    try:
        with open("/proc/stat", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("btime "):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def load_current_state(name):
    """Nur einen persistent gespeicherten Stand des aktuellen PGX-Boots laden."""
    value = load_state(name)
    boot = boot_time()
    if value and boot is not None and value.get("boot") != boot:
        return {}
    return value


def _source_usage(history):
    if not isinstance(history, dict):
        return empty_usage()
    total = history.get("total")
    return total if isinstance(total, dict) else empty_usage()


def _history_range(history, ollama=False):
    if not isinstance(history, dict):
        return None
    if ollama:
        first = history.get("journal_first")
        last = history.get("journal_last")
        if first is None:
            first = history.get("first")
        if last is None:
            last = history.get("last")
    else:
        coverage = history.get("coverage") or {}
        first = coverage.get("first")
        last = coverage.get("last")
        if first is None:
            first = history.get("first")
        if last is None:
            last = history.get("last")
    if first is None or last is None:
        return None
    return (
        time.strftime("%d.%m. %H:%M", time.localtime(first)),
        time.strftime("%d.%m. %H:%M", time.localtime(last)),
    )


def _boot_label(value):
    return time.strftime("%d.%m. %H:%M", time.localtime(value))


def usage_notes(usage):
    """Kurze Hinweise auf nicht bewertbare Requests für eine Anzeige."""
    notes = []
    for key, label in (
        ("unpriced", "o. Preis"), ("unknown", "Modell unbekannt"),
        ("incomplete", "unvollständig"),
    ):
        value = int(round(usage.get(key, 0) or 0))
        if value:
            notes.append(f"{value} {label}")
    return " · ".join(notes)


def _vllm_has_snapshots(history):
    """Ob für vLLM überhaupt Messpunkte und damit Deltas vorliegen."""
    if not isinstance(history, dict):
        return False
    coverage = history.get("coverage") or {}
    try:
        return float(coverage.get("snapshots", 0) or 0) > 0
    except (TypeError, ValueError):
        return False


def _history_available(history, vllm_backend=False):
    """Ob ein Backend einen verwertbaren persistent gespeicherten Stand hat."""
    if not isinstance(history, dict) or not history:
        return False
    # Ein vLLM-Stand ohne Snapshot ist nur eine leere Baseline. Sein EUR-Wert
    # darf deshalb nicht wie eine gemessene Null oder eine Rückrechnung aussehen.
    if vllm_backend and "coverage" in history and not _vllm_has_snapshots(history):
        return False
    return True


def _day_usage(history, dates=None):
    """Summe der Tageswerte; ``dates=None`` meint alle gespeicherten Tage."""
    result = empty_usage()
    if not isinstance(history, dict):
        return result
    days = history.get("days") or {}
    if not isinstance(days, dict):
        return result
    for key, value in days.items():
        try:
            day = dt.date.fromisoformat(str(key))
        except (TypeError, ValueError):
            continue
        if dates is not None and day not in dates:
            continue
        if isinstance(value, dict):
            add_usage(result, value)
    return result


def _coverage_gaps(history):
    """Lücken aus der globalen vLLM-Abdeckungsstatistik zählen."""
    if not isinstance(history, dict) or not _vllm_has_snapshots(history):
        return 0
    coverage = history.get("coverage") or {}
    if not isinstance(coverage, dict):
        return 0
    result = 0
    for key in (
        "baselines", "boundaries", "restarts", "incomplete",
        "new_groups", "missing_groups",
    ):
        try:
            result += int(coverage.get(key, 0) or 0)
        except (TypeError, ValueError):
            pass
    return result


def _period_gaps(history, dates=None):
    """Anzahl der bekannten nicht zuordenbaren Perioden in einem Zeitraum."""
    if not isinstance(history, dict):
        return 0
    day_gaps = history.get("day_gaps") or {}
    result = 0
    if isinstance(day_gaps, dict):
        for key, value in day_gaps.items():
            try:
                day = dt.date.fromisoformat(str(key))
                count = int(value or 0)
            except (TypeError, ValueError):
                continue
            if dates is None or day in dates:
                result += count
    # Ältere Stände können Lücken nur in coverage speichern. Nur verwenden,
    # wenn keine Tageslücken vorhanden sind, damit nichts doppelt gezählt wird.
    if not result and dates is None:
        result = _coverage_gaps(history)
    return result


def _cost_row(label, usage, ollama_usage, vllm_usage,
              ollama_available, vllm_available, *, prefix="", suffix="",
              partial=False, gaps=0, unassigned_gaps=False):
    """Eine kompakte Kostenzeile mit Gesamt- und Backend-Teilsummen."""
    if ollama_available or vllm_available:
        amount = eur(usage["eur"])
    else:
        amount = "…"
    if partial and amount != "…":
        # >= ist eine bekannte Untergrenze, kein geschätzter Fehlwert.
        amount = "≥" + amount
    ollama_text = eur(ollama_usage["eur"]) if ollama_available else "…"
    vllm_text = eur(vllm_usage["eur"]) if vllm_available else "…"
    detail = f"O {ollama_text} + v {vllm_text}"
    if prefix:
        detail = f"{prefix} · {detail}"
    notes = [suffix] if suffix else []
    if gaps:
        notes.append(f"{gaps} Lücke" if gaps == 1 else f"{gaps} Lücken")
    elif unassigned_gaps:
        notes.append("Lücken möglich")
    if notes:
        detail += " · " + " · ".join(notes)
    return f"{label:<19}{amount:>10}  {detail}"


def cost_summary(ollama_history=None, vllm_history=None, now=None):
    """Drei gemeinsame EUR-Zeilen für Heute, ISO-Woche und Boot-Teilsumme.

    Heute und Woche summieren nur tageweise zuordenbare Werte aus **beiden**
    Backends. ``gesamt`` verwendet die Gesamtteilsummen des aktuellen PGX-Boots.
    Mitternachts- und Messlücken werden nicht aufgeteilt oder hochgerechnet;
    ``≥`` und ``Lücke`` machen die bekannte Untergrenze sichtbar.
    """
    now = time.time() if now is None else now
    today = dt.datetime.fromtimestamp(now).date()
    week_start = today - dt.timedelta(days=today.weekday())
    week_dates = {week_start + dt.timedelta(days=index) for index in range(7)}
    ollama_available = _history_available(ollama_history)
    vllm_available = _history_available(vllm_history, vllm_backend=True)

    def values(dates=None, total=False):
        if total:
            o_usage = (
                _source_usage(ollama_history) if ollama_available
                else empty_usage()
            )
            v_usage = (
                _source_usage(vllm_history) if vllm_available
                else empty_usage()
            )
        else:
            o_usage = (
                _day_usage(ollama_history, dates) if ollama_available
                else empty_usage()
            )
            v_usage = (
                _day_usage(vllm_history, dates) if vllm_available
                else empty_usage()
            )
        usage = empty_usage()
        add_usage(usage, o_usage)
        add_usage(usage, v_usage)
        gaps = _period_gaps(ollama_history, dates)
        gaps += _period_gaps(vllm_history, dates)
        # Für eine einzelne Periode sind nur Tageslücken zuweisbar.
        # Bleiben globale vLLM-Lücken ohne Tageszuordnung, ist die Summe ebenso
        # nur eine Untergrenze; die mögliche Lücke wird ohne erfundene Zahl genannt.
        unassigned_gaps = (
            dates is not None and not gaps
            and (_coverage_gaps(ollama_history) + _coverage_gaps(vllm_history) > 0)
        )
        incomplete = any(
            usage.get(key, 0) for key in ("unpriced", "unknown", "incomplete")
        )
        partial = (
            not ollama_available or not vllm_available or bool(gaps)
            or bool(incomplete) or unassigned_gaps
        )
        return usage, o_usage, v_usage, partial, gaps, unassigned_gaps

    lines = []
    for label, dates, total, prefix, suffix in (
        ("Kosten heute", {today}, False, "", ""),
        ("Kosten diese Woche", week_dates, False, "Mo–So", ""),
        # Die vorhandene Historie ist bewusst auf den aktuellen Boot begrenzt.
        ("Kosten gesamt", None, True, "", "Teilsumme · Boot"),
    ):
        usage, o_usage, v_usage, partial, gaps, unassigned_gaps = values(
            dates, total
        )
        if total:
            # Auch ohne erkennbare Messlücke ist dies nur die bekannte Boot-
            # Teilsumme, nie eine behauptete Vollständigkeit über frühere Boots.
            partial = True
        lines.append(_cost_row(
            label, usage, o_usage, v_usage, ollama_available, vllm_available,
            prefix=prefix, suffix=suffix, partial=partial, gaps=gaps,
            unassigned_gaps=unassigned_gaps,
        ))
    return lines


def history_summary(ollama_history=None, vllm_history=None, details=False, now=None):
    """Kompatibler Wrapper; Details nur auf ausdrücklichen Wunsch."""
    lines = cost_summary(ollama_history, vllm_history, now=now)
    if details:
        lines.extend(history_details(ollama_history, vllm_history))
    return lines


def history_details(ollama_history=None, vllm_history=None):
    """Alle gespeicherten Modell- und Tageswerte für eine ausführliche Ausgabe."""
    lines = []
    for label, candidate in (("Ollama", ollama_history), ("vLLM", vllm_history)):
        if not isinstance(candidate, dict):
            continue
        models = candidate.get("models") or {}
        if models:
            lines.append(f"{label} Modelle:")
            for name, usage in sorted(models.items()):
                text = (
                    f"  {name}: {eur(usage.get('eur', 0))} · "
                    f"{int(round(usage.get('n', 0)))} Anfr. · "
                    f"{tok(usage.get('in', 0))} In · {tok(usage.get('out', 0))} Out"
                )
                notes = usage_notes(usage)
                lines.append(text + (f" · {notes}" if notes else ""))
        days = candidate.get("days") or {}
        if days:
            lines.append(f"{label} Tage:")
            for date, usage in sorted(days.items()):
                text = (
                    f"  {date}: {eur(usage.get('eur', 0))} · "
                    f"{int(round(usage.get('n', 0)))} Anfr. · "
                    f"{tok(usage.get('in', 0))} In · {tok(usage.get('out', 0))} Out"
                )
                notes = usage_notes(usage)
                lines.append(text + (f" · {notes}" if notes else ""))
        day_gaps = candidate.get("day_gaps") or {}
        if day_gaps:
            lines.append(f"{label} Messlücken:")
            for date, count in sorted(day_gaps.items()):
                lines.append(f"  {date}: {int(count)} nicht zuordenbare Periode(n)")
    return lines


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
    lines = [f"{BOLD}{title}{RST}  {time.strftime('%H:%M:%S')}"]
    try:
        used, total = ram()
        percent = used / total
        color = GRN if percent < 0.75 else YEL if percent < 0.9 else RED
        model_text = (
            f"  Modelle {model_gb:.0f} GB"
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
