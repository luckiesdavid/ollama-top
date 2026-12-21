# llm-top

Gemeinsamer Terminal-Monitor für **Ollama** und **vLLM**. Die App kombiniert die
Systemanzeige, Modellnamen und API-Preise beider bisherigen Programme, aber behält
ihre unterschiedlichen Datenquellen und semantischen Grenzen bei.

## Installation unter Linux

```bash
mkdir -p ~/projects ~/.local/bin
git clone https://github.com/luckiesdavid/llm-top.git ~/projects/llm-top
ln -s ~/projects/llm-top/llm-top.py ~/.local/bin/llm-top
```

Für den Befehl `llm-top` und den optionalen GNOME-Starter muss `~/.local/bin` im Suchpfad liegen. Die externen Skripte für `switch` sind separat einzurichten.

## Starten

```bash
# Backend automatisch erkennen
python3 ~/projects/llm-top/llm-top.py

# Backend ausdrücklich wählen
python3 ~/projects/llm-top/llm-top.py --backend ollama
python3 ~/projects/llm-top/llm-top.py --backend vllm

# vLLM an einer anderen Adresse oder einmalig abfragen
python3 ~/projects/llm-top/llm-top.py --backend vllm --url http://127.0.0.1:8000 --once
```

`LLM_TOP_BACKEND=ollama` oder `LLM_TOP_BACKEND=vllm` legt das Standard-Backend
fest. `VLLM_URL` und `VLLM_API_KEY` werden wie bei `vllm-top` ausgewertet. Bei
`--backend auto` wird kein Backend geraten, wenn beide gleichzeitig erreichbar
sind; dann ist eine ausdrückliche Auswahl nötig.

## Backend tatsächlich umschalten

In der laufenden Monitor-Ansicht steht dezent abgesetzt und mit einer Leerzeile
getrennt ganz unten der Hinweis: **Strg+O** für Ollama und **Strg+V** für vLLM.
Zum Wechseln werden ausschließlich diese beiden Tastenkombinationen ausgewertet;
die normalen Tasten O und V schalten nicht um. **Q** beendet den Monitor
weiterhin, ohne dass dieser zusätzliche Schlüssel im Hinweis erscheint.

Der Wechsel verwendet dabei dieselben vorhandenen Skripte wie die einmaligen
Befehle:

```bash
llm-top switch ollama
llm-top switch vllm
# Alternativ:
llm-top --switch ollama
llm-top --switch vllm
```

**Achtung:** Der Wechsel stoppt den anderen Server. Das Ziel wird über
`~/projects/vllm/run_ollama` beziehungsweise `~/projects/vllm/run_vllm` gestartet;
die Skripte sperren gleichzeitige Wechsel und warten auf die API-Bereitschaft.
Für Ollama kann dabei `sudo` einen Passwortprompt ausgeben. Die Oberfläche gibt
das Terminal deshalb vorher wieder frei; das Wechsel-Skript läuft im Vordergrund.
Danach startet `llm-top` automatisch die Zielansicht, ohne das Programm neu zu
starten. Schlägt der Wechsel fehl, bleibt die bisherige Ansicht mit einer
sichtbaren Fehlermeldung geöffnet. `LLM_TOP_SWITCH_DIR` kann das Verzeichnis der
Wechsel-Skripte überschreiben.

Die einmaligen `switch`- beziehungsweise `--switch`-Befehle führen den Wechsel
allein aus und enden danach. Die gemeinsame Kopfzeile zeigt außerdem eine aktive
Ollama-Sperre während eines vLLM-Modellwechsels sowie danach an, wenn Ollama
pausiert ist und ein vLLM-Container läuft. Der Status wird in beiden
Backend-Ansichten angezeigt.

Der Starter [llm-top.sh](./llm-top.sh) öffnet bei Bedarf ein Terminalfenster und
reicht Argumente weiter. Beenden mit **Q** oder **Strg+C**.

## Aufbau

| Datei | Zweck |
|---|---|
| `llm-top.py` | CLI, Backend-Erkennung und gemeinsame Abfrageschleife |
| `llm_top_common.py` | RAM/Netz/GPU-Kopfzeile, Modellnamen, Preise und Formatierung |
| `llm_top_ollama.py` | Ollama-Journal-, Runner- und Slot-Auswertung |
| `llm_top_vllm.py` | vLLM-Prometheus-Parsing, Raten und aggregierte Tabelle |
| `llm-top.sh` | Terminal-Starter |
| `llm-top.desktop` | App-Menü-Eintrag |
| `tests/test_llm_top.py` | Parser-, Raten-, Tastensteuerungs- und Wechsel-Tests |

Ollama zeigt weiterhin Slots und Einzelrequests aus Logs. vLLM zeigt weiterhin
nur aggregierte `/metrics`-Werte; es werden keine Request- oder Slot-IDs erfunden.

Alle API-Gegenwerte werden in **EUR** angezeigt. Die bisherigen Referenzpreise
wurden mit `1 USD = 0,85 EUR` umgerechnet. Für `nemochonk-nano` (Mistral 5 Nano)
sind zusätzlich die Cache-Preise hinterlegt: Input `0,08925 €`, gecachtes Input
`0,010625 €` und Output `0,255 €` pro Million Tokens. Gecachte Prompt-Tokens
werden mit dem separaten Cache-Preis statt mit dem normalen Input-Preis berechnet.

Beide Backend-Ansichten zeigen oben drei gemeinsame EUR-Zeilen:
**Kosten heute**, **Kosten diese Woche** (Montag bis Sonntag) und
**Kosten gesamt**. `O` und `v` zeigen die bekannten Ollama- beziehungsweise
vLLM-Anteile; die erste Zahl summiert beide Backends.

- Ollama wertet das Journal seit dem aktuellen PGX-Boot aus. Ältere Boots werden
  nicht übernommen. Bekannte Tokens unvollständiger Requests bleiben in den Token-
  Summen, erhalten aber keinen geschätzten EUR-Gegenwert.
- vLLM speichert aggregierte `/metrics`-Snapshots im XDG-State. Die erste
  Stichprobe ist nur eine Baseline; gezählt werden ausschließlich beobachtete,
  nichtnegative Zähler-Deltas. Werte vor Monitorbeginn oder Serverstart sowie
  Neustart-, fehlenden und Mitternachtsperioden werden nicht hochgerechnet.

**Kosten gesamt** ist deshalb die bekannte Teilsumme des aktuellen PGX-Boots, keine
vollständige Summe über frühere Boots. `≥` und `Lücke(n)` kennzeichnen fehlende
oder nicht bewertbare Werte; fehlende Perioden werden nicht geschätzt. Die
Stundenanzeige bleibt eine Momentaufnahme und benötigt zwei Stichproben.

## Installation als Befehl

```bash
chmod +x ~/projects/llm-top/llm-top.py ~/projects/llm-top/llm-top.sh
ln -s ~/projects/llm-top/llm-top.py ~/.local/bin/llm-top
cp ~/projects/llm-top/llm-top.desktop ~/.local/share/applications/
```

Danach reicht `llm-top` oder `llm-top --backend vllm`. Zum Entfernen:

```bash
rm ~/.local/bin/llm-top ~/.local/share/applications/llm-top.desktop
```

## Tests

```bash
cd ~/projects/llm-top
python3 -m unittest discover -s tests -v
```

Voraussetzungen sind Python 3.8 oder neuer sowie das jeweilige Backend. Für
Ollama werden Lesezugriff auf sein systemd-Journal und optional `nvidia-smi`
benötigt; für vLLM wird die Prometheus-Schnittstelle `/metrics` benötigt.

## llm-top – Verzeichnisstruktur

Mit `llm-top` startest du den Monitor für Ollama und vLLM. Der Befehl `~/.local/bin/llm-top` verweist auf `~/projects/llm-top/llm-top.py`.

Die folgenden Dateien sind in Git erfasst.

```text
~/projects/llm-top/
├── .gitignore
├── README.md
├── llm-top.desktop
├── llm-top.py
├── llm-top.sh
├── llm_top_common.py
├── llm_top_ollama.py
├── llm_top_vllm.py
└── tests/
    └── test_llm_top.py
```
