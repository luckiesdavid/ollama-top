#!/usr/bin/env python3
"""vllm-top: Live-Token-Raten aus den oeffentlichen vLLM-Metriken.

Die /metrics-API enthaelt modell- und engineweise Zaehler, aber keine
Request- oder Slot-IDs. Diese Ansicht zeigt deshalb aggregierte Raten und
Histogramme, niemals erfundene EinzelRequests oder Slots.

Aufruf: python3 vllm-top.py [--url http://127.0.0.1:8000] [--once]
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from collections import deque

DEFAULT_URL = os.environ.get("VLLM_URL", "http://127.0.0.1:8000")
POLL_INTERVAL = 0.5
RATE_WINDOW = 3.0
W = 80
DIM, BOLD, GRN, YEL, CYN, RED, RST = (
    "\033[2m", "\033[1m", "\033[32m", "\033[33m", "\033[36m",
    "\033[31m", "\033[0m",
)

# Optionale Cloud-API-Gegenwerte (Input, Output) in EUR pro 1 Mio. Tokens.
# Sie sind keine Kosten des lokalen Betriebs. Ein Praefix reicht.
# Die bisherigen USD-Werte wurden mit 1 USD = 0,85 EUR umgerechnet.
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
PRICES["nemochonk-nano"] = (0.08925, 0.255)
CACHED_PRICES = {"nemochonk-nano": 0.010625}

# Nur diese Metriken werden fuer die Gruppenbildung benoetigt. Histogramm-
# Buckets und _created-Messwerte werden durch die exakten Namen ausgeschlossen.
METRIC_NAMES = {
    "vllm:prompt_tokens_total",
    "vllm:prompt_tokens_cached_total",
    "vllm:generation_tokens_total",
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc",
    "vllm:request_success_total",
    "vllm:request_prompt_tokens_sum",
    "vllm:request_generation_tokens_sum",
    "vllm:request_prefill_kv_computed_tokens_sum",
    "vllm:request_prefill_time_seconds_sum",
    "vllm:request_time_per_output_token_seconds_sum",
    "vllm:request_time_per_output_token_seconds_count",
    "vllm:spec_decode_num_accepted_tokens_total",
    "vllm:spec_decode_num_draft_tokens_total",
}

SAMPLE_RE = re.compile(r"^([^\s{]+)(?:\{(.*)\})?\s+(\S+)(?:\s+\d+)?$")
LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')


def _label_value(value):
    return value.replace(r"\n", "\n").replace(r'\"', '"').replace(r"\\", "\\")


def parse_metrics(text):
    """Prometheus-Text in {(name, sortierte Labels): Wert} umwandeln.

    Exakte Metriknamen sind wichtig: etwa request_success_total und
    request_success_created sind verschiedene Messgrößen. Ungueltige oder
    wertlose Zeilen werden uebersprungen.
    """
    samples = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        match = SAMPLE_RE.match(line.strip())
        if not match:
            continue
        name, raw_labels, raw_value = match.groups()
        try:
            value = float(raw_value)
        except ValueError:
            continue
        labels = tuple(sorted(
            (key, _label_value(val)) for key, val in LABEL_RE.findall(raw_labels or "")
        ))
        samples[(name, labels)] = value
    return samples


def _group(labels):
    return labels.get("model_name", "?"), labels.get("engine", "?")


def metric_groups(samples):
    """Alle relevanten (Modell, Engine)-Gruppen, sortiert."""
    groups = set()
    for (name, raw_labels), _ in samples.items():
        if name not in METRIC_NAMES:
            continue
        labels = dict(raw_labels)
        if "model_name" in labels:
            groups.add(_group(labels))
    return sorted(groups)


def metric_sum(samples, name, group=None):
    """Summe ueber alle zusaetzlichen Labels einer Metric.

    Mit group=(modell, engine) wird nur diese Gruppe summiert; ohne group
    werden alle Gruppen addiert. Fehlt der Messwert, ist das Ergebnis None.
    """
    total = 0.0
    found = False
    for (metric, raw_labels), value in samples.items():
        if metric != name:
            continue
        labels = dict(raw_labels)
        key = _group(labels)
        if group is not None and key != group:
            continue
        total += value
        found = True
    return total if found else None


def number(value, default=0.0):
    return default if value is None else value


def spec_acceptance(samples, group):
    accepted = metric_sum(samples, "vllm:spec_decode_num_accepted_tokens_total", group)
    drafted = metric_sum(samples, "vllm:spec_decode_num_draft_tokens_total", group)
    if accepted is None or not drafted:
        return None
    return accepted / drafted


def completed_stats(samples, group):
    """Aggregierte Histogramm-Werte abgeschlossener Requests.

    vLLM speichert pro abgeschlossenem Request auch mean_time_per_output_token.
    count/sum ist daher der reziproke arithmetische Mittelwert dieser
    Sekunden-ueber-Token-Werte (harmonisches Mittel der Request-t/s).
    """
    count = metric_sum(samples, "vllm:request_success_total", group)
    prompt = metric_sum(samples, "vllm:request_prompt_tokens_sum", group)
    generation = metric_sum(samples, "vllm:request_generation_tokens_sum", group)
    prefill_tokens = metric_sum(
        samples, "vllm:request_prefill_kv_computed_tokens_sum", group)
    prefill_time = metric_sum(
        samples, "vllm:request_prefill_time_seconds_sum", group)
    tpt_count = metric_sum(
        samples, "vllm:request_time_per_output_token_seconds_count", group)
    tpt_sum = metric_sum(
        samples, "vllm:request_time_per_output_token_seconds_sum", group)
    return {
        "count": count,
        "prompt_avg": prompt / count if count and prompt is not None else None,
        "generation_avg": generation / count if count and generation is not None else None,
        "prefill_rate": prefill_tokens / prefill_time
        if prefill_tokens is not None and prefill_time else None,
        "output_rate": tpt_count / tpt_sum if tpt_count is not None and tpt_sum else None,
        "spec": spec_acceptance(samples, group),
    }


class RateTracker:
    """Gleitende Counter-Deltas ueber etwa drei Sekunden."""

    def __init__(self):
        self.history = deque()

    def add(self, samples, now):
        self.history.append((now, samples))
        # Alte Snapshots nur so lange behalten, dass auch nachPausen ein
        # aussagekraeftiges Fenster moeglich bleibt.
        while len(self.history) > 2 and now - self.history[0][0] > RATE_WINDOW + 3:
            self.history.popleft()

    def rate(self, name, group):
        if len(self.history) < 2:
            return None
        now, current = self.history[-1]
        target = now - RATE_WINDOW
        old = None
        for snapshot in self.history:
            if snapshot[0] <= target:
                old = snapshot
            else:
                break
        if old is None:
            old = self.history[0]
        if old[1] is current:
            return None
        dt = now - old[0]
        if dt < 0.75:
            return None
        before = metric_sum(old[1], name, group)
        after = metric_sum(current, name, group)
        if before is None or after is None:
            return None
        delta = after - before
        # Ein negativer Delta steht fuer Reset/Neustart des vLLM-Prozesses.
        return delta / dt if delta >= 0 else None


class Monitor:
    def __init__(self, url):
        self.url = url.rstrip("/")
        self.api_key = os.environ.get("VLLM_API_KEY")
        self.tracker = RateTracker()
        self.samples = {}
        self.models = []
        self.version = ""
        self.load = None
        self.error = None
        self.last_metadata = 0.0

    def fetch(self, path):
        headers = {"Authorization": "Bearer " + self.api_key} if self.api_key else {}
        request = urllib.request.Request(self.url + path, headers=headers)
        with urllib.request.urlopen(request, timeout=2) as response:
            return response.read().decode("utf-8", "replace")

    def refresh_metadata(self):
        try:
            data = json.loads(self.fetch("/v1/models"))
            self.models = [m.get("id", "?") for m in data.get("data", [])]
        except Exception:
            pass
        try:
            raw_version = self.fetch("/version").strip()
            try:
                decoded = json.loads(raw_version)
                self.version = (decoded.get("version", raw_version)
                                if isinstance(decoded, dict) else str(decoded))
            except json.JSONDecodeError:
                self.version = raw_version
        except Exception:
            pass
        try:
            self.load = json.loads(self.fetch("/load")).get("server_load")
        except Exception:
            pass
        self.last_metadata = time.monotonic()

    def poll(self):
        samples = parse_metrics(self.fetch("/metrics"))
        if not samples:
            raise ValueError("keine lesbaren Prometheus-Samples")
        self.samples = samples
        self.tracker.add(samples, time.monotonic())
        self.error = None
        if time.monotonic() - self.last_metadata > 15:
            self.refresh_metadata()

    def groups(self):
        groups = metric_groups(self.samples)
        known_models = {model for model, _ in groups}
        groups += sorted((model, "?") for model in self.models
                         if model not in known_models)
        return sorted(groups)


def base_name(name):
    match = re.match(r"^(?:hf\.co|huggingface\.co)/[^/]+/(.+?)(?:-GGUF)?(?::.*)?$", name, re.I)
    return match.group(1) if match else name


def short(name):
    base, _, tag = base_name(name).partition(":")
    tag = "" if tag == "latest" else tag.split("-")[0]
    parts = base.split("-")
    for length in range(len(parts), 0, -1):
        candidate = "-".join(parts[:length]) + (":" + tag if tag else "")
        if len(candidate) <= 13:
            return candidate
    return candidate[:13]


def price_of(name):
    normalized = base_name(name).lower()
    for key, prices in PRICES.items():
        if normalized.startswith(key.lower()):
            return prices
    return None


def cached_price_of(name):
    normalized = base_name(name).lower()
    for key, price in CACHED_PRICES.items():
        if normalized.startswith(key.lower()):
            return price
    return None


def token_cost(prompt, generation, prices, cached_price=None, cached_prompt=0):
    """API-Gegenwert in EUR fuer Tokenzahlen oder Token-Raten."""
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
    values = {}
    with open("/proc/meminfo") as handle:
        for line in handle:
            key, value = line.split(":", 1)
            values[key] = int(value.split()[0])
    return ((values["MemTotal"] - values["MemAvailable"]) / 1048576,
            values["MemTotal"] / 1048576)


_gpu = {"time": 0.0, "value": None}


def gpu():
    if time.time() - _gpu["time"] > 2:
        _gpu["time"] = time.time()
        try:
            output = subprocess.run(
                ["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,power.draw,clocks.sm",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=3, check=True).stdout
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


_net = {"time": 0.0, "previous": {}, "rx": 0.0, "tx": 0.0,
        "interface": None, "speed": -1}


def _default_iface():
    try:
        output = subprocess.run(["ip", "route", "show", "default"],
                                capture_output=True, text=True, timeout=3).stdout
        match = re.search(r"\bdev (\S+)", output)
        return match.group(1) if match else None
    except (OSError, subprocess.SubprocessError):
        return None


def net():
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
        _net["interface"] = default if default in current else max(
            (name for name in current if name != "lo"),
            key=lambda name: sum(current[name]), default=None)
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
        _net["rx"] = (_net["rx"] * (1 - alpha) + max(0, rx - old_rx) / dt * alpha
                      if rx >= old_rx else 0.0)
        _net["tx"] = (_net["tx"] * (1 - alpha) + max(0, tx - old_tx) / dt * alpha
                      if tx >= old_tx else 0.0)
    _net["previous"] = current
    _net["time"] = now
    return interface, _net["rx"], _net["tx"], _net["speed"]


def byte_rate(value):
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.0f} {unit}/s" if unit == "B" else f"{value:.1f} {unit}/s"
        value /= 1024.0


def tok(value):
    value = int(round(value))
    if value >= 1000000:
        return f"{value / 1000000:.1f}M"
    if value >= 1000:
        return f"{value / 1000:.0f}k"
    return str(value)


def bar(percent, width=10):
    filled = int(round(max(0, min(1, percent)) * width))
    return "█" * filled + "░" * (width - filled)


def eur(value):
    return f"{value:.4f}€" if value < 1 else f"{value:.2f}€"


def rate_cell(value, pending=False):
    if value is None:
        return "…" if pending else "–"
    return f"{value:.1f}" if value < 1000 else f"{value:.0f}"


def _count_cell(value):
    return str(int(round(value))) if value is not None else "–"


def _token_cell(value):
    return tok(value) if value is not None else "–"


def _percent_cell(value):
    return f"{value * 100:3.0f}%" if value is not None else "–"


def render(monitor):
    models = monitor.models or sorted({group[0] for group in monitor.groups()})
    title = ", ".join(models) if models else "vLLM"
    lines = [f"{BOLD}{title}{RST}  {DIM}{time.strftime('%H:%M:%S')}{RST}"]
    try:
        used, total = ram()
        percent = used / total
        color = GRN if percent < 0.75 else YEL if percent < 0.9 else RED
        lines.append(f"RAM {color}{bar(percent, 16)}{RST} {used:5.1f}/{total:.0f} GB {percent * 100:3.0f}%")
    except (OSError, KeyError, ValueError, ZeroDivisionError):
        pass
    network = net()
    if network:
        _, rx, tx, _ = network
        lines.append(f"NET {CYN}↓ {byte_rate(rx)}{RST}  {CYN}↑ {byte_rate(tx)}{RST}")
    gpu_values = gpu()
    if gpu_values:
        temperature, utilization, power, mhz = gpu_values
        temp_color = GRN if (temperature or 0) < 70 else YEL if (temperature or 0) < 85 else RED
        lines.append(
            f"GPU {temp_color}{f'{temperature:.0f} °C' if temperature is not None else '– °C':>6}{RST}  "
            f"Last {f'{utilization:.0f}' if utilization is not None else '–':>3} %  "
            f"{f'{power:.0f}' if power is not None else '–':>4} W  "
            f"{f'{mhz:.0f}' if mhz is not None else '–':>5} MHz")
    version = f" · vLLM {monitor.version}" if monitor.version else ""
    load = f" · Load {monitor.load}" if monitor.load is not None else ""
    lines.append(f"{DIM}{monitor.url}{version}{load} · aggregierte /metrics-Werte{RST}")
    if monitor.error:
        lines.append(f"{RED}API: {monitor.error}{RST}")
    lines.append("")

    header = (f"{'Modell':<14}{'Eng':<4}{'Run':>4} {'Wait':>4}  "
              f"{'Out t/s':>7} {'Ø t/s':>7} {'Prefill':>8} {'KV':>6} {'Spec':>6}")
    lines.append(f"{BOLD}{header}{RST}")
    lines.append("─" * W)
    rows = []
    for model, engine in monitor.groups():
        group = (model, engine)
        running = metric_sum(monitor.samples, "vllm:num_requests_running", group)
        waiting = metric_sum(monitor.samples, "vllm:num_requests_waiting", group)
        live_output = monitor.tracker.rate("vllm:generation_tokens_total", group)
        live_prefill = monitor.tracker.rate("vllm:prompt_tokens_total", group)
        stats = completed_stats(monitor.samples, group)
        kv = metric_sum(monitor.samples, "vllm:kv_cache_usage_perc", group)
        row = {
            "model": model, "engine": engine, "running": running, "waiting": waiting,
            "live_output": live_output, "live_prefill": live_prefill, "stats": stats,
        }
        rows.append(row)
        color = GRN if number(running) > 0 else YEL if number(waiting) > 0 else DIM
        text = (f"{short(model):<14}{engine:<4}{_count_cell(running):>4} {_count_cell(waiting):>4}  "
                f"{rate_cell(live_output, True):>7} {rate_cell(stats['output_rate']):>7} "
                f"{rate_cell(live_prefill, True):>8} {_percent_cell(kv):>6} "
                f"{_percent_cell(stats['spec']):>6}")
        lines.append(color + text + RST)
    if not rows:
        lines.append(f"{DIM}keine vLLM-Metriken verfügbar{RST}")
    lines.append("─" * W)
    total_running = sum(number(row["running"]) for row in rows)
    total_waiting = sum(number(row["waiting"]) for row in rows)
    total_output = sum(number(row["live_output"]) for row in rows)
    total_prefill = sum(number(row["live_prefill"]) for row in rows)
    output_text = rate_cell(total_output) if any(row["live_output"] is not None for row in rows) else "…"
    prefill_text = rate_cell(total_prefill) if any(row["live_prefill"] is not None for row in rows) else "…"
    lines.append(f"{BOLD}Σ {total_running:.0f} laufend · {total_waiting:.0f} wartend · "
                 f"Out {output_text} t/s · Prefill {prefill_text} t/s{RST}")
    total_requests = number(metric_sum(monitor.samples, "vllm:request_success_total"))
    total_prompt = number(metric_sum(monitor.samples, "vllm:prompt_tokens_total"))
    total_generation = number(metric_sum(monitor.samples, "vllm:generation_tokens_total"))
    lines.append(f"{DIM}Zähler seit vLLM-Start: {tok(total_prompt)} In · "
                 f"{tok(total_generation)} Out · {int(total_requests)} Anfr.{RST}")
    cached_metric_present = metric_sum(
        monitor.samples, "vllm:prompt_tokens_cached_total") is not None
    api_hour = 0.0
    live_priced = False
    api_since_start = 0.0
    since_start_priced = False
    for row in rows:
        group = (row["model"], row["engine"])
        prices = price_of(row["model"])
        cached_price = cached_price_of(row["model"])
        prompt = metric_sum(monitor.samples, "vllm:prompt_tokens_total", group)
        generation = metric_sum(
            monitor.samples, "vllm:generation_tokens_total", group)
        cached = metric_sum(
            monitor.samples, "vllm:prompt_tokens_cached_total", group)
        cost = token_cost(prompt, generation, prices, cached_price, cached)
        if cost is not None:
            api_since_start += cost
            since_start_priced = True

        live_cached = None
        if cached_metric_present:
            live_cached = monitor.tracker.rate(
                "vllm:prompt_tokens_cached_total", group)
        elif prices is not None:
            live_cached = 0.0
        if (
            prices is not None
            and row["live_prefill"] is not None
            and row["live_output"] is not None
            and (live_cached is not None or not cached_metric_present)
        ):
            live_cost = token_cost(
                row["live_prefill"], row["live_output"], prices,
                cached_price, live_cached or 0,
            )
            if live_cost is not None:
                api_hour += live_cost * 3600
                live_priced = True

    api_text = eur(api_hour) + "/h" if live_priced else "–"
    lines.append(f"API-Gegenwert jetzt {CYN}{api_text:>9}{RST}  "
                 f"{DIM}keine Request-/Slot-IDs in /metrics{RST}")
    since_start_text = eur(api_since_start) if since_start_priced else "–"
    lines.append(f"API-Gegenwert seit Start {CYN}{since_start_text:>9}{RST}  "
                 f"{DIM}Token-Zähler seit vLLM-Start{RST}")
    lines.append("")

    lines.append(f"{BOLD}Abgeschlossene Requests (aggregiert seit vLLM-Start){RST}")
    completed_header = (f"{'Modell':<14}{'Eng':<4}{'Anfr.':>6}{'PromptØ':>8}"
                        f"{'OutØ':>8}{'PP/s':>8}{'Out t/s':>8}{'Spec':>6}")
    lines.append(f"{BOLD}{completed_header}{RST}")
    lines.append("─" * W)
    for row in rows:
        stats = row["stats"]
        text = (f"{short(row['model']):<14}{row['engine']:<4}{_count_cell(stats['count']):>6}"
                f"{_token_cell(stats['prompt_avg']):>8}{_token_cell(stats['generation_avg']):>8}"
                f"{rate_cell(stats['prefill_rate']):>8}{rate_cell(stats['output_rate']):>8}"
                f"{_percent_cell(stats['spec']):>6}")
        lines.append(text)
    if not rows:
        lines.append(f"{DIM}–{RST}")
    lines.append(f"{DIM}PP/s = neu berechnete Prefill-Tokens / Prefill-Zeit; "
                 f"Out t/s = harmonisches Mittel der Request-Werte.{RST}")
    sys.stdout.write("\033[H" + "\033[K\n".join(lines) + "\033[K\n\033[J")
    sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL, help="vLLM-API-Basis-URL")
    parser.add_argument("--once", action="store_true", help="einmal abfragen und beenden")
    args = parser.parse_args()
    monitor = Monitor(args.url)
    sys.stdout.write("\033[?25l\033[2J")
    try:
        while True:
            try:
                monitor.poll()
            except Exception as error:
                monitor.error = str(error)
            render(monitor)
            if args.once:
                return 1 if monitor.error and not monitor.samples else 0
            time.sleep(POLL_INTERVAL)
    except KeyboardInterrupt:
        return 0
    finally:
        sys.stdout.write("\033[?25h\n")


if __name__ == "__main__":
    sys.exit(main())
