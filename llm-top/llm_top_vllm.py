#!/usr/bin/env python3
"""vLLM-Backend für llm-top.

Die Werte kommen ausschließlich aus der öffentlichen Prometheus-Schnittstelle
`/metrics`. vLLM stellt dort keine Request- oder Slot-IDs bereit; die Anzeige
bleibt daher aggregiert.
"""
import json
import os
import re
import sys
import time
import urllib.request
from collections import deque

from llm_top_common import BOLD, CYN, DIM, GRN, RED, RST, YEL
from llm_top_common import cached_price_of, control_hint, eur, price_of, short, subdued_frame, system_header, tok, token_cost


DEFAULT_URL = os.environ.get("VLLM_URL", "http://127.0.0.1:8000")
POLL_INTERVAL = 0.5
RATE_WINDOW = 3.0
W = 63  # kompakte Tabellenbreite

# Nur diese Metriken werden für die Gruppenbildung benötigt. Histogramm-Buckets
# und _created-Messwerte werden durch die exakten Namen ausgeschlossen.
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
    """Prometheus-Text in {(name, sortierte Labels): Wert} umwandeln."""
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
    """Summe über alle zusätzlichen Labels einer Metric."""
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
    """Aggregierte Histogramm-Werte abgeschlossener Requests."""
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
    """Gleitende Counter-Deltas über etwa drei Sekunden."""

    def __init__(self):
        self.history = deque()

    def add(self, samples, now):
        self.history.append((now, samples))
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
        return delta / dt if delta >= 0 else None


class Monitor:
    def __init__(self, url, api_key=None):
        self.url = url.rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("VLLM_API_KEY")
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
                self.version = (
                    decoded.get("version", raw_version)
                    if isinstance(decoded, dict) else str(decoded)
                )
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
        groups += sorted(
            (model, "?") for model in self.models if model not in known_models
        )
        return sorted(groups)


def _count_cell(value):
    return str(int(round(value))) if value is not None else "–"


def _token_cell(value):
    return tok(value) if value is not None else "–"


def _percent_cell(value):
    return f"{value * 100:3.0f}%" if value is not None else "–"


def _rate_cell(value, pending=False):
    if value is None:
        return "…" if pending else "–"
    return f"{value:.1f}" if value < 1000 else f"{value:.0f}"


def render(monitor, notice=None):
    models = monitor.models or sorted({group[0] for group in monitor.groups()})
    title = ", ".join(models) if models else "vLLM"
    lines = system_header(title)
    version = f"vLLM {monitor.version}" if monitor.version else ""
    load = f"Load {monitor.load}" if monitor.load is not None else ""
    details = " · ".join(
        part for part in (version, load, "aggregierte /metrics-Werte") if part
    )
    lines.append(f"{DIM}{monitor.url}{RST}")
    lines.append(f"{DIM}{details}{RST}")
    if monitor.error:
        lines.append(f"{RED}API: {monitor.error}{RST}")
    if notice:
        lines.append(f"{YEL}{notice}{RST}")
    lines.append("")

    header = (
        f"{'Modell':<13}{'Eng':<4}{'Run':>3} {'Wait':>4}  "
        f"{'Out t/s':>7} {'Ø t/s':>7} {'Prefill':>8} {'KV':>5} {'Spec':>5}"
    )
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
            "model": model,
            "engine": engine,
            "running": running,
            "waiting": waiting,
            "live_output": live_output,
            "live_prefill": live_prefill,
            "stats": stats,
        }
        rows.append(row)
        color = GRN if number(running) > 0 else YEL if number(waiting) > 0 else DIM
        text = (
            f"{short(model):<13}{engine:<4}{_count_cell(running):>3} "
            f"{_count_cell(waiting):>4}  {_rate_cell(live_output, True):>7} "
            f"{_rate_cell(stats['output_rate']):>7} {_rate_cell(live_prefill, True):>8} "
            f"{_percent_cell(kv):>5} {_percent_cell(stats['spec']):>5}"
        )
        lines.append(color + text + RST)
    if not rows:
        lines.append(f"{DIM}keine vLLM-Metriken verfügbar{RST}")
    lines.append("─" * W)
    total_running = sum(number(row["running"]) for row in rows)
    total_waiting = sum(number(row["waiting"]) for row in rows)
    total_output = sum(number(row["live_output"]) for row in rows)
    total_prefill = sum(number(row["live_prefill"]) for row in rows)
    output_text = (
        _rate_cell(total_output)
        if any(row["live_output"] is not None for row in rows) else "…"
    )
    prefill_text = (
        _rate_cell(total_prefill)
        if any(row["live_prefill"] is not None for row in rows) else "…"
    )
    lines.append(
        f"{BOLD}Σ {total_running:.0f} laufend · {total_waiting:.0f} wartend · "
        f"Out {output_text} t/s · Prefill {prefill_text} t/s{RST}"
    )
    total_requests = number(metric_sum(monitor.samples, "vllm:request_success_total"))
    total_prompt = number(metric_sum(monitor.samples, "vllm:prompt_tokens_total"))
    total_generation = number(metric_sum(monitor.samples, "vllm:generation_tokens_total"))
    lines.append(
        f"{DIM}Zähler seit vLLM-Start: {tok(total_prompt)} In · "
        f"{tok(total_generation)} Out · {int(total_requests)} Anfr.{RST}"
    )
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
            # Bei älteren vLLM-Versionen fehlt die Cache-Metrik; dann wird
            # der normale Input-Preis für alle Prompt-Tokens verwendet.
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
    lines.append(
        f"API-Gegenwert jetzt {CYN}{api_text:>9}{RST}"
    )
    lines.append(f"{DIM}keine Request-/Slot-IDs in /metrics{RST}")
    since_start_text = eur(api_since_start) if since_start_priced else "–"
    lines.append(
        f"API-Gegenwert seit Start {CYN}{since_start_text:>9}{RST}"
    )
    lines.append(f"{DIM}Token-Zähler seit vLLM-Start{RST}")
    lines.append("")

    lines.append(f"{BOLD}Abgeschlossene Requests (aggregiert seit vLLM-Start){RST}")
    completed_header = (
        f"{'Modell':<13}{'Eng':<4}{'Anfr.':>6}{'PromptØ':>8}"
        f"{'OutØ':>8}{'PP/s':>8}{'Out t/s':>8}{'Spec':>8}"
    )
    lines.append(f"{BOLD}{completed_header}{RST}")
    lines.append("─" * W)
    for row in rows:
        stats = row["stats"]
        text = (
            f"{short(row['model']):<13}{row['engine']:<4}{_count_cell(stats['count']):>6}"
            f"{_token_cell(stats['prompt_avg']):>8}{_token_cell(stats['generation_avg']):>8}"
            f"{_rate_cell(stats['prefill_rate']):>8}{_rate_cell(stats['output_rate']):>8}"
            f"{_percent_cell(stats['spec']):>8}"
        )
        lines.append(text)
    if not rows:
        lines.append(f"{DIM}–{RST}")
    lines.append(
        f"{DIM}PP/s = Prefill-Tokens / Prefill-Zeit;{RST}"
    )
    lines.append(
        f"{DIM}Out t/s = harmonisches Mittel der Request-Werte.{RST}"
    )
    # Dezent abgesetzt ganz unten: nur die zwei Wechsel-Tastenkombinationen.
    lines.append("")
    lines.append(control_hint())
    frame = subdued_frame(lines)
    sys.stdout.write("\033[H" + "\033[K\n".join(frame) + "\033[K\n\033[0m\033[J")
    sys.stdout.flush()


class VllmBackend:
    """Einheitliche Backend-Schnittstelle für das gemeinsame Programm."""

    name = "vllm"

    def __init__(self, url=DEFAULT_URL):
        self.monitor = Monitor(url)
        self.notice = None

    def start(self):
        pass

    def poll(self):
        try:
            self.monitor.poll()
        except Exception as error:
            self.monitor.error = str(error)

    def render(self):
        render(self.monitor, self.notice)

    def close(self):
        pass

    @property
    def failed(self):
        return bool(self.monitor.error and not self.monitor.samples)
