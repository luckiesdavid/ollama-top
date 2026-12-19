# ollama-top

Live-Anzeige der **echten** Performance von Ollama im Terminal: Token-Raten pro paralleler Anfrage,
RAM-, Netzwerk- und GPU-Auslastung sowie der Preis, den dieselben Tokens bei einem Cloud-API-Anbieter kosten würden –
pro Anfrage, pro Stunde und für den ganzen Tag.

## Weitere Monitor-Versionen

- [`llm-top/`](./llm-top/README.md): gemeinsamer Monitor für Ollama und vLLM,
  einschließlich Backend-Wechsel.
- [`vllm-top/`](./vllm-top/README.md): eigenständige vLLM-Ansicht mit aggregierten
  `/metrics`-Werten und EUR-Gegenwerten.

```
qwen4:35b-a3b, qwen3.8:27b  20:32:15
RAM ███████░░░░░░░░░  50.6/122 GB  42%  Modelle 41 GB
NET ↓ 23.8 MiB/s  ↑ 579.8 KiB/s
GPU  61 °C  Last  91 %    41 W   2509 MHz
API $/1M In/Out: qwen4:35b 0.06/0.36 · qwen3.8:27b 0.5/3

Modell        S Status      t/s  Ø t/s    Tok.  Prefill
────────────────────────────────────────────────────────────────
qwen4:35b     0 gen        54.8   54.5     165
qwen4:35b     1 idle          –      –       –
qwen3.8:27b   0 prefill    1200      –     300  ████░░░░░░  43%
qwen3.8:27b   1 idle          –      –       –
────────────────────────────────────────────────────────────────
Σ               2 aktiv    54.8   54.5
API-Gegenwert jetzt   $0.0711/h   heute 5.5M In · 312k Out
API-Kosten heute      $0.7724  266 Anfr.

Zeit     Modell        S Prompt  PP/s   Out   t/s  Dr.    Preis
────────────────────────────────────────────────────────────────
20:32:15 qwen4:35b     1    422  1462   107  38.5  37%  $0.0001
...
```

## Starten

| Weg | Aufruf |
|---|---|
| Terminal (überall) | `ollama-top` |
| Direkt | `python3 ~/projects/ollama-top/ollama-top.py` |
| Doppelklick | `ollama-top.sh` (öffnet ein eigenes Terminalfenster) |
| App-Menü | Super-Taste → „ollama-top“ |

Beenden mit **Strg+C**.

## Wie es funktioniert

Ollama startet für jedes Modell einen `llama-server`-Prozess. Dieser schreibt alle ~3 Sekunden
Messwerte ins Systemlog (`journalctl -u ollama`), z. B.:

```
slot print_timing: id  0 | task 1134 | n_gen = 2210, tg = 33.12 t/s, tg_3s = 29.22 t/s
```

`ollama-top` liest beim Start das Log **ab Mitternacht** ein (für die Tageskosten) und danach ab
genau dieser Stelle live weiter (`journalctl --show-cursor`, dann `-f --after-cursor`). Ein einfaches
`journalctl -f --since today` reicht nicht: Es liefert nur die Zeilen seit dem letzten Neustart des
Ollama-Dienstes.
Es stellt keine eigenen Anfragen an Ollama und misst nichts selbst – angezeigt wird, was die
Anfragen deiner Programme (Open WebUI, Continue, `ollama run` …) tatsächlich leisten.

Zusätzlich abgefragt werden:
- `ollama ps` (alle 15 s): geladene Modelle und ihr Speicherbedarf
- `nvidia-smi` (alle 2 s): GPU-Temperatur, Auslastung, Leistung, Takt
- `/proc/meminfo`: RAM-Auslastung
- `/proc/net/dev`: Netzwerk-Auslastung (Rx/Tx-Rate des Defaultroute-Interfaces, über ~4 s gemittelt)
- `pgrep llama-server` (alle 15 s): laufende Runner mit Port, Modelldatei und Slot-Anzahl
  (`-np`, entspricht `OLLAMA_NUM_PARALLEL`)
- `http://127.0.0.1:<port>/slots` jedes Runners (jede Sekunde): welche Task-Nummer auf welchem Slot läuft
- Ollama-API `/api/tags` und `/api/show` (nur wenn eine unbekannte Modelldatei auftaucht):
  Modelldatei → Modellname. Das lädt kein Modell.

### Zuordnung zum Modell

Die Logzeilen nennen kein Modell, nur Slot und Task-Nummer – und bei mehreren geladenen Modellen
hat jedes einen eigenen Slot 0, 1 …. Das Modell wird pro Anfrage **einmal beim Start** („new prompt“)
festgelegt und gilt dann für alle ihre Zeilen.

**Live (exakt):**
1. `pgrep` liefert pro Runner Port und Modelldatei (`--model …/blobs/sha256-…`).
2. Die Ollama-API (`/api/show` → `FROM …`) übersetzt die Modelldatei in den Namen
   (z. B. `qwen4:35b-a3b`), ersatzweise die Manifeste unter `/usr/share/ollama/.ollama/models/manifests`.
3. Beim Start einer Anfrage wird sofort die `/slots`-Schnittstelle aller Runner abgefragt. Sie verrät,
   welche Task gerade auf welchem Slot läuft → (Slot, Task) → Modell.

**Rückblick (Anfragen von vor dem Programmstart, rekonstruiert):**
Ollama protokolliert jeden Runner-Start (`starting llama-server` mit Modelldatei, `-c` und `-np`),
fehlgeschlagene Ladevorgänge und die Zahl geladener Runner; direkt nach dem Start steht außerdem der
Modellname im Log (`template selection`). So lassen sich auch inzwischen gelöschte Modelle benennen. Daraus wird nachgespielt, welche Modelle
zu jedem Zeitpunkt geladen waren. Eine Anfrage geht an den Runner mit passender Kontextgröße pro Slot
(`n_ctx_slot`) und fortlaufenden Task-Nummern. War nur ein Modell geladen, ist das eindeutig.

## Die Anzeige im Detail

**Kopf**
- **Zeile 1:** geladene Modelle (voller Name) und Uhrzeit
- **RAM:** belegt = Gesamt − verfügbar (Datei-Cache zählt nicht). Grün < 75 %, gelb < 90 %, sonst rot.
  „Modelle“ = Speicher der geladenen Modelle laut `ollama ps`. Beim GB10 teilen sich CPU und GPU
  den Speicher, daher ist das auch der für Modelle relevante Wert.
- **NET:** ↓ Rx- und ↑ Tx-Rate des Interfaces mit der Defaultroute (sonst des fleißigsten
  Nicht-Loopback-Interfaces), über ~4 s gemittelt.
- **GPU:** Temperatur (grün < 70 °C, gelb < 85 °C, sonst rot), Auslastung, Leistung, Takt
- **API $/1M In/Out:** hinterlegte Preise der geladenen Modelle in US-$ pro 1 Mio. Tokens (siehe unten)

**Modellnamen in den Tabellen** sind gekürzt (höchstens 13 Zeichen): der Tag nur bis zum ersten
`-`, `:latest` entfällt, und bei zu langen Namen werden hinten Namensteile weggelassen, z. B.
`qwen4:35b-a3b` → `qwen4:35b`, `qwen3-coder-next` → `qwen3-coder`, `mistral-small-4-oc` → `mistral-small`,
`nemotron-3.5-super:120b` → `nemotron:120b`, `devstral-small-2` → `devstral`. Bei Modellen direkt von
Hugging Face fallen Herkunft und Quantisierung weg: `hf.co/Aleph-Alpha/Bienenelfe-1.1-GGUF:Q4_K_M` → `Bienenelfe`.
Der volle Name steht in Zeile 1.

**Slots** – eine Zeile pro Modell und paralleler Anfrage (S = Slot-Nummer), immer alle Slots aller
geladenen Modelle, damit die Tabelle stabil bleibt:

| Status | Bedeutung |
|---|---|
| `idle` | keine Anfrage |
| `prefill` | Prompt wird eingelesen. *jetzt t/s* = Einlese-Rate, Balken = Fortschritt. `läuft …`, wenn Ollama keinen Fortschritt meldet (kurze oder gecachte Prompts). |
| `gen` | Tokens werden erzeugt. *jetzt t/s* = Rate der letzten 3 s, *Ø* = Schnitt der Anfrage. `…` direkt nach dem Start, bis die erste Messung kommt (~3 s). |

**Σ** – Summe aller Slots aller Modelle = Gesamtdurchsatz der Maschine.
**API-Gegenwert jetzt** – was die aktuelle Generierungsrate pro Stunde als Cloud-API kosten würde
(nur Output, jeder Slot mit dem Preis seines Modells).
**API-Kosten heute** – Summe aller heute abgeschlossenen Anfragen seit Mitternacht, jede mit dem Preis
ihres Modells, dazu Anzahl Anfragen und Tokens (In = ganze Prompts, Out = erzeugte Tokens).
Anfragen an Modelle ohne Preis werden mitgezählt und gelb als „o. Preis“ ausgewiesen.
Um Mitternacht beginnt die Summe von vorn.

**Zuletzt abgeschlossen** – die letzten 5 Anfragen:

| Spalte | Bedeutung |
|---|---|
| Modell, S | gekürzter Modellname und Slot. `?` = Modell unbekannt (siehe Grenzen) |
| Prompt | tatsächlich neu verarbeitete Prompt-Tokens (ohne Cache-Treffer) |
| PP/s | Prefill-Rate (Prompt einlesen) |
| Out | erzeugte Tokens |
| t/s | Generierungsrate |
| Dr. | Trefferquote des Speculative Decoding (MTP-Entwürfe, die übernommen wurden) |
| Preis | API-Gegenwert der Anfrage mit dem Preis ihres Modells: **ganzer** Prompt × Input-Preis + Output × Output-Preis |

## API-Preise anpassen

Oben in `ollama-top.py`:

```python
PRICES = {
    "qwen4:35b-a3b": (0.06, 0.36),   # (Input, Output) in US-$ pro 1 Mio. Tokens
    ...
}
```

Hinterlegt sind (Stand 13.12.2026):

| Modell | Input | Output | Quelle |
|---|---:|---:|---|
| `qwen4:35b-a3b` | 0.06 | 0.36 | Alibaba Cloud Model Studio, Listenpreis Singapur |
| `qwen3.8:27b` | 0.50 | 3.00 | Alibaba Cloud Model Studio, Listenpreis Singapur |
| `qwen3-coder-next` | 0.12 | 0.80 | Alibaba (DashScope), Listenpreis |
| `laguna-s-2.1` | 0.09 | 0.18 | Poolside über OpenRouter |
| `inkling-2-mini` | 0.15 | 0.50 | Thinking Machines (Tinker), Listenpreis |
| `Bienenelfe-1.1` | 0.41 | 0.78 | Opper (EU), Listenpreis – Aleph Alpha selbst veröffentlicht keinen Token-Preis |
| `gpt-oss:120b` | 0.15 | 0.60 | Together AI / Groq / Azure (kein Herstellerpreis) |
| `nemotron-3.5-super:120b` | 0.20 | 0.50 | NVIDIA API-Katalog (serverless) |
| `mistral-small-4…` | 0.15 | 0.60 | Mistral AI, Listenpreis (gilt auch für `mistral-small-4-oc`) |
| `devstral-small-2` | 0.10 | 0.30 | Mistral AI, Listenpreis |
| `deepseek-r1:32b` | 0.29 | 0.29 | OpenRouter (R1-Distill-Qwen-32B), kein Herstellerpreis |
| `qwen2.5-coder:0.5b` | 0.10 | 0.10 | Fireworks AI, kein Herstellerpreis |

Die Preise schwanken je nach Anbieter teils um ein Mehrfaches. Gewählt wurde, wo vorhanden, der
Listenpreis des Herstellers, sonst ein verbreiteter Anbieterpreis.

Schlüssel ist der Modellname aus `ollama ps` (ein Präfix reicht, Groß-/Kleinschreibung egal). Bei
Hugging-Face-Modellen (`hf.co/<org>/<name>-GGUF:<quant>`) zählt nur `<name>`. Jede Anfrage wird mit dem
Preis ihres eigenen Modells berechnet; Modelle ohne Eintrag zeigen `–` als Preis. Der Preis ist eher
eine Obergrenze: Cloud-Anbieter rechnen gecachte Prompt-Tokens günstiger ab.

## Installation als Befehl

`ollama-top` ist als Verknüpfung in `~/.local/bin` angelegt (liegt bei Ubuntu im `PATH`):

```bash
ln -s ~/projects/ollama-top/ollama-top.py ~/.local/bin/ollama-top
```

Änderungen am Skript gelten dadurch sofort. **Das Skript muss in `~/projects/ollama-top` bleiben** –
nach dem Verschieben die Verknüpfung neu anlegen. Entfernen:

```bash
rm ~/.local/bin/ollama-top ~/.local/share/applications/ollama-top.desktop
```

## Dateien

| Datei | Zweck |
|---|---|
| `ollama-top.py` | das Programm (Python 3, keine Zusatzpakete) |
| `ollama-top.sh` | Starter per Doppelklick; öffnet ohne Terminal selbst ein `gnome-terminal` (66×26) |
| `ollama-top.desktop` | Eintrag fürs App-Menü, Kopie liegt in `~/.local/share/applications/` |

## Voraussetzungen

- Ollama als systemd-Dienst `ollama` mit llama.cpp-Runner (`llama-server`)
- Leserechte auf das Journal (Benutzer in Gruppe `systemd-journal` oder `adm`)
- `nvidia-smi` für die GPU-Zeile (fehlt sie, wird die Zeile ausgelassen)
- Python ≥ 3.8

## Bekannte Grenzen

- **Rückblick ist rekonstruiert:** Anfragen von vor dem Programmstart werden aus den Runner-Starts im
  Log zugeordnet. Waren mehrere Modelle gleichzeitig geladen *und* gleichzeitig beschäftigt, kann eine
  Anfrage dem falschen Modell (und damit Preis) zugeschlagen werden. Ab Programmstart ist die
  Zuordnung exakt.
- **Modell `?`:** Modelldatei ließ sich weder über die API noch über das Log einem Namen zuordnen.
- Läuft ein Runner mit `--no-slots`, fehlt die `/slots`-Schnittstelle; dann wird auch live nur
  rekonstruiert.
- **Tageskosten** stehen nur, solange das Journal zurückreicht (Standard: deutlich länger als ein Tag).
- Die Logzeilen stammen von llama.cpp; ändert ein Ollama-Update das Format, müssen die regulären
  Ausdrücke oben im Skript angepasst werden.
