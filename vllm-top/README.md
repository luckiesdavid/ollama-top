# vllm-top

Live-Anzeige der **echten vLLM-Token-Raten** im Terminal: Output- und Prefill-Rate,
laufende und wartende Requests, KV-Cache, Speculative Decoding sowie RAM-, Netzwerk-
und GPU-Auslastung. Die Bedienung und die Terminaloptik orientieren sich an
`ollama-top`.

```
nemochonk-nano  22:31:48
RAM ████████████░░░░░░░░  102.3/122 GB  84%
NET ↓ 23.8 MiB/s  ↑ 579.8 KiB/s
GPU  63 °C  Last  96 %    37 W   2489 MHz
http://127.0.0.1:8000 · vLLM 0.1.dev1 · aggregierte /metrics-Werte

Modell        Eng  Run Wait  Out t/s  Ø t/s  Prefill    KV   Spec
────────────────────────────────────────────────────────────────────
nemochonk     0      1    0     52.5   52.5     1200    42%   42%
────────────────────────────────────────────────────────────────────
Σ 1 laufend · 0 wartend · Out 52.5 t/s · Prefill 1200 t/s
Zähler seit vLLM-Start: 1.5M In · 65k Out · 36 Anfr.
API-Gegenwert jetzt        –  keine Request-/Slot-IDs in /metrics
API-Gegenwert seit Start  0.4870€  Token-Zähler seit vLLM-Start

Abgeschlossene Requests (aggregiert seit vLLM-Start)
Modell        Eng  Anfr.  PromptØ    OutØ    PP/s  Out t/s   Spec
────────────────────────────────────────────────────────────────────
nemochonk     0      36     42k      2k    2421     52.5    42%
PP/s = neu berechnete Prefill-Tokens / Prefill-Zeit; Out t/s = harmonisches Mittel der Request-Werte.
```

## Starten

| Weg | Aufruf |
|---|---|
| Terminal (nach Installation) | `vllm-top` |
| Direkt | `python3 ~/projects/vllm-top/vllm-top.py` |
| Starter | `~/projects/vllm-top/vllm-top.sh` |
| App-Menü | Super-Taste → „vllm-top“ |
| Einmal testen | `python3 ~/projects/vllm-top/vllm-top.py --once` |

Alternativer Server: `python3 vllm-top.py --url http://127.0.0.1:8000` oder die
Umgebungsvariable `VLLM_URL`. Falls die API einen Bearer-Token verlangt:
`VLLM_API_KEY=... python3 vllm-top.py`. Beenden mit **Strg+C**.

## Wie die Raten entstehen

Das Programm liest ausschließlich die öffentlich exposierte Prometheus-Schnittstelle
`GET /metrics` und berechnet aus zwei Messzeitpunkten die Deltas:

| Anzeige | vLLM-Messgröße | Bedeutung |
|---|---|---|
| **Out t/s** | `vllm:generation_tokens_total` | neu erzeugte Output-Tokens pro Sekunde, gleitendes Fenster von etwa 3 s |
| **Prefill** | `vllm:prompt_tokens_total` | Prompt-Tokens laut vLLM pro Sekunde, gleitendes Fenster von etwa 3 s |
| **Run / Wait** | `vllm:num_requests_running`, `vllm:num_requests_waiting` | aktuelle aggregierte Gauge-Werte |
| **KV** | `vllm:kv_cache_usage_perc` | KV-Cache-Auslastung in Prozent |
| **Spec** | `vllm:spec_decode_num_accepted_tokens_total` / `..._draft_tokens_total` | kumulierte Akzeptanzquote |

Die Werte werden nach `model_name` und `engine` gruppiert. Bei mehreren Finish-Grund-
Labeln wird `vllm:request_success_total` für die Anzahl abgeschlossener Requests summiert.
Ein Counter-Reset oder ein vLLM-Neustart erzeugt keine negative Rate; bis zur nächsten
stabilen Messung steht stattdessen `…` beziehungsweise `–`.

### Abgeschlossene Requests

Die untere Tabelle ist ebenfalls aggregiert, aber über die Request-Histogramme seit dem
Start des vLLM-Servers:

- **Anfr.**: Summe von `vllm:request_success_total` über alle Finish-Gründe.
- **PromptØ / OutØ**: Histogramm-Summen geteilt durch die Anzahl.
- **PP/s**: `request_prefill_kv_computed_tokens_sum` geteilt durch
  `request_prefill_time_seconds_sum`. Diese Tokens sind laut vLLM die neu berechneten
  Prefill-Tokens ohne Cache-Treffer.
- **Out t/s**: `request_time_per_output_token_seconds_count` geteilt durch dessen
  `_sum`. vLLM speichert pro Request `mean_time_per_output_token`; der Kehrwert des
  arithmetischen Mittels dieser Sekunden-über-Token-Werte ist das harmonische Mittel
  der Request-t/s. Es ist kein Live-Durchsatz.

**Wichtige Grenze:** `/metrics` enthält auf diesem Server keine öffentlichen
Request-IDs, Slot-IDs oder eine Liste aktiver Requests. Deshalb gibt es bewusst keine
Einzel-Slot-Tabelle und keine erfundenen Einzelergebnisse. `--enable-per-request-metrics`
liefert zwar zusätzliche Metriken in API-Antworten einzelner Requests, macht `/metrics`
aber nicht zu einer Request-/Slot-Liste. Für exakte Live-Werte pro Request wären eine
eigene Proxy-/Log-Auswertung oder die Auswertung dieser Response-Metriken nötig.

Die Zeile **Zähler seit vLLM-Start** sind kumulative Serverzähler, keine Tageskosten
und keine seit Programmstart gemessenen Werte. **API-Gegenwert jetzt** verwendet die
aktuellen Input-, Cache- und Output-Raten. **API-Gegenwert seit Start** wertet dagegen
die bereits vorhandenen Token-Zähler seit vLLM-Start aus und berücksichtigt dadurch
auch Tokens vor dem Start des Monitorprogramms. Alle Beträge sind EUR-Gegenwerte,
keine lokalen Betriebskosten. Modelle ohne Preisentry zeigen `–`.

## API-Preise anpassen

Oben in `vllm-top.py`:

```python
PRICES = {
    "mistral-small-4": (0.1275, 0.51),  # (Input, Output) EUR pro 1 Mio. Tokens
    "nemochonk-nano": (0.08925, 0.255),
}
CACHED_PRICES = {"nemochonk-nano": 0.010625}
```

Ein Modellnamenspräfix reicht; die Suche ist case-insensitiv. Die mitgelieferten
Gegenwerte sind Momentaufnahmen und schwanken je nach Anbieter. Für Mistral 5 Nano
sind die Cache-Preise separat hinterlegt. Die bisherigen USD-Referenzpreise wurden
mit `1 USD = 0,85 EUR` umgerechnet. Für lokale vLLM-Betriebskosten sind sie nicht
gemeint.

## Installation als Befehl

```bash
chmod +x ~/projects/vllm-top/vllm-top.py ~/projects/vllm-top/vllm-top.sh
ln -s ~/projects/vllm-top/vllm-top.py ~/.local/bin/vllm-top
cp ~/projects/vllm-top/vllm-top.desktop ~/.local/share/applications/
```

Entfernen:

```bash
rm ~/.local/bin/vllm-top ~/.local/share/applications/vllm-top.desktop
```

## Dateien

| Datei | Zweck |
|---|---|
| `vllm-top.py` | Programm mit Standardbibliothek, Prometheus-Parser und Terminalansicht |
| `vllm-top.sh` | Starter; öffnet bei Bedarf `gnome-terminal` (80×28) |
| `vllm-top.desktop` | App-Menü-Eintrag |
| `tests/test_vllm_top.py` | Parser-, Aggregations- und Rate-Tests |

## Voraussetzungen und Tests

- vLLM mit aktivierter Prometheus-Schnittstelle `/metrics` (Standard bei `vllm serve`)
- Python ≥ 3.8, keine Zusatzpakete für das Programm
- optional `nvidia-smi` für die GPU-Zeile; fehlt sie, wird sie ausgelassen
- optional `ip` für die Erkennung des Defaultroute-Interfaces

Tests ausführen:

```bash
cd ~/projects/vllm-top
python3 -m unittest discover -s tests -v
```
