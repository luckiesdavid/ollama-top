#!/usr/bin/env python3
"""Ollama-Backend für llm-top: Token-Raten aus den llama-server-Logs.

Liest `journalctl -fu ollama` (ab Mitternacht) und zeigt pro Modell und Slot (parallele Anfrage):
  - Prefill (Prompt-Verarbeitung) mit Fortschritt und t/s
  - Generierung: aktuelle t/s (letzte 3 s) und Durchschnitt
  - Summe aller Slots = Gesamtdurchsatz der Maschine
und darunter die zuletzt abgeschlossenen Anfragen, jeweils mit dem Preis, den dieselben
Tokens bei einem Cloud-API-Anbieter kosten würden (Preise in PRICES), plus die API-Kosten von heute.
Dazu im Kopf: RAM-Auslastung, Netzwerk-Auslastung (Rx/Tx-Rate des Defaultroute-Interfaces) und GPU-Daten.

Aufruf:  python3 llm-top.py --backend ollama      (Strg+C beendet)
"""
import glob
import json
import os
import queue
import threading
import re
import subprocess
import sys
import time
import urllib.request
from collections import deque

import llm_top_common as common

STALE_S = 8  # ohne neue Logzeile so lange -> Slot gilt als idle

# Preise und Formatierungen werden zentral im Common-Modul gepflegt.
PRICES = common.PRICES
base_name = common.base_name
short = common.short
price_of = common.price_of
gpu = common.gpu
ram = common.ram
net = common.net
rate_fmt = common.rate_fmt
eur = common.eur
tok = common.tok
bar = common.bar
DIM = common.DIM
BOLD = common.BOLD
GRN = common.GRN
YEL = common.YEL
CYN = common.CYN
RED = common.RED
RST = common.RST

RE_LINE = re.compile(r"^(\d+\.\d+)\s+\S+\s+[^:]+:\s?(.*)$")  # journalctl -o short-unix
RE_ID = re.compile(r"id\s+(\d+)\s*\|\s*task\s+(-?\d+)")
RE_GEN = re.compile(r"n_gen\s*=\s*(\d+),\s*tg\s*=\s*([\d.]+)\s*t/s,\s*tg_3s\s*=\s*([\d.]+)")
RE_PP = re.compile(r"prompt processing, n_tokens\s*=\s*(\d+),\s*progress\s*=\s*([\d.]+).*?/\s*([\d.]+) tokens per second")
RE_NEW = re.compile(r"new prompt, n_ctx_slot\s*=\s*(\d+).*task\.n_tokens\s*=\s*(\d+)")
RE_PEVAL = re.compile(r"prompt eval time\s*=\s*([\d.]+) ms\s*/\s*(\d+) tokens.*?([\d.]+) tokens per second")
RE_EVAL = re.compile(r"^\s*eval time\s*=\s*([\d.]+) ms\s*/\s*(\d+) tokens.*?([\d.]+) tokens per second")
RE_DRAFT = re.compile(r"draft acceptance\s*=\s*([\d.]+)")
RE_INIT = re.compile(r"init sampler")  # Prompt fertig eingelesen -> Generierung beginnt
RE_STOP = re.compile(r"stop processing: n_tokens\s*=\s*(\d+)")
RE_SLOTLINE = (RE_NEW, RE_INIT, RE_PP, RE_GEN, RE_PEVAL, RE_EVAL, RE_DRAFT, RE_STOP)

slots = {}            # (modell, slot-id) -> dict
done = deque(maxlen=8)
pending = {}          # (slot-id, task) -> dict mit Abschlusswerten
today = {"date": time.strftime("%Y-%m-%d"), "n": 0, "in": 0, "out": 0, "eur": 0.0, "unpriced": 0}
START = time.time()

# --- Welche Logzeile gehört zu welchem Modell? ---------------------------------------------------
# Alle llama-server-Runner schreiben ins selbe Log, ohne Modellnamen.
#  live:      Jeder Runner hat eine HTTP-Schnittstelle /slots, die zeigt, welche Task-Nummer auf welchem
#             Slot läuft -> (slot-id, task) -> Modell. Exakt.
#  Rückblick: Für Anfragen von vor dem Start werden die Runner-Starts im Log nachverfolgt
#             ("starting llama-server" mit Modelldatei, Kontext und Slot-Anzahl). Eine neue Anfrage
#             wird dem passenden Runner zugeordnet (gleiche Kontextgröße pro Slot, fortlaufende
#             Task-Nummern). Heuristik, bei nur einem geladenen Modell aber eindeutig.
MANIFESTS = "/usr/share/ollama/.ollama/models/manifests"
runners = []          # laufende Runner: [{"name", "port", "np"}]
log_runners = []      # aus dem Log rekonstruiert: [{"name", "nctx", "last_task"}]
task_model = {}       # (slot-id, task) -> modellname (aus /slots)
guess_model = {}      # (slot-id, task) -> modellname (aus dem Log rekonstruiert)
assigned = {}         # (slot-id, task) -> modellname, einmal beim Start der Anfrage festgelegt
_blob_names = {}      # sha256-Digest der Modelldatei -> "name:tag"
_learned = {}         # dito, aus dem Log gelernt (bleibt beim Neuladen von _blob_names erhalten)
_last_poll = 0.0


def api(path, body=None):
    req = urllib.request.Request("http://127.0.0.1:11434" + path, data=json.dumps(body).encode() if body else None)
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.load(resp)


def blob_names():
    """Ordnet jeder Modelldatei (Blob) ihren Ollama-Namen zu: über die API (/api/show -> FROM),
    ersatzweise über die Manifeste. Lädt kein Modell."""
    names = {}
    try:
        for m in api("/api/tags").get("models", []):
            mf = api("/api/show", {"model": m["name"]}).get("modelfile", "")
            f = re.search(r"^FROM \S*/(sha256-[0-9a-f]+)", mf, re.M)
            if f:
                names[f.group(1)] = m["name"]
    except Exception:
        pass
    for f in glob.glob(os.path.join(MANIFESTS, "**", "*"), recursive=True):
        if not os.path.isfile(f):
            continue
        try:
            layers = json.load(open(f)).get("layers", [])
        except Exception:
            continue
        parts = os.path.relpath(f, MANIFESTS).split(os.sep)   # host/namespace/modell/tag
        name = (parts[-2] if parts[1] == "library" else "/".join(parts[1:-1])) + ":" + parts[-1]
        for l in layers:
            if l.get("mediaType") == "application/vnd.ollama.image.model":
                names.setdefault(l["digest"].replace(":", "-"), name)
    return names


def name_of_blob(blob):
    global _blob_names
    if blob in _learned:
        return _learned[blob]
    if blob and blob not in _blob_names and time.time() - _blob_names.get("_t", 0) > 30:
        _blob_names = blob_names()
        _blob_names["_t"] = time.time()  # gelöschte Modelle nicht ständig neu suchen
    return _blob_names.get(blob, "?")


def find_runners():
    """Laufende llama-server: Port, Slot-Anzahl (-np) und Modellname."""
    try:
        out = subprocess.run(["pgrep", "-a", "llama-server"], capture_output=True, text=True, timeout=3).stdout
    except Exception:
        return runners
    found = []
    for l in out.splitlines():
        port = re.search(r"--port (\d+)", l)
        model = re.search(r"--model \S*/(sha256-[0-9a-f]+)", l)
        np_ = re.search(r"(?:-np|--parallel) (\d+)", l)
        if port:
            found.append({"name": name_of_blob(model.group(1) if model else ""), "port": int(port.group(1)),
                          "np": int(np_.group(1)) if np_ else 1})
    return sorted(found, key=lambda r: r["name"])


def set_runners(new):
    """Neue Runner-Liste übernehmen. Slots von Modell, die nicht mehr laufen, sofort auf idle setzen,
    damit die Anzeige nicht bis zur nächsten pgrep-Prüfung (und über die Stale-Frist hinaus) weiter
    'gen'/'prefill' zeigt, obwohl Ollama das Modell längst entladen hat."""
    global runners, task_model, guess_model, assigned
    gone = {r["name"] for r in runners} - {r["name"] for r in new}
    if gone:
        for k, s in slots.items():
            if k[0] in gone and s["state"] != "idle":
                s.update(state="idle", task=None)
        # Zuordnungen auf entladene Modelle verwerfen: (slot-id, task)paare werden vom nachfolgenden
        # Runner neu durchlaufen und würden sonst dessen Logzeilen dem toten Modell zuordnen.
        for d in (task_model, guess_model, assigned):
            for k in [k for k, v in d.items() if v in gone]:
                del d[k]
    runners = new


def poll_slots():
    """Fragt /slots aller Runner ab und merkt sich (slot-id, task) -> Modell."""
    global _last_poll
    _last_poll = time.time()
    for r in runners:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{r['port']}/slots", timeout=0.3) as resp:
                for sl in json.load(resp):
                    if sl.get("id_task", -1) >= 0:
                        task_model[(sl["id"], sl["id_task"])] = r["name"]
        except Exception:
            pass


def track_runner(msg):
    """Runner-Start/-Ende aus Ollamas eigenen Logzeilen nachverfolgen."""
    global log_runners
    if 'msg="starting llama-server"' in msg:
        blob = re.search(r"--model \S*/(sha256-[0-9a-f]+)", msg)
        c = re.search(r" -c (\d+)", msg)
        np_ = re.search(r" (?:-np|--parallel) (\d+)", msg)
        n = int(np_.group(1)) if np_ else 1
        log_runners.append({"name": name_of_blob(blob.group(1) if blob else ""), "blob": blob.group(1) if blob else "",
                            "nctx": int(c.group(1)) // n if c else None, "last_task": -1})
    elif 'msg="template selection"' in msg and log_runners and log_runners[-1]["name"] == "?":
        # Direkt nach dem Start nennt Ollama den Modellnamen – damit lassen sich auch inzwischen
        # gelöschte Modelle benennen, deren Modelldatei die API nicht mehr kennt.
        m = re.search(r"model=(\S+)", msg)
        if m:
            name = re.sub(r"^registry\.ollama\.ai/library/", "", m.group(1))
            log_runners[-1]["name"] = name
            if log_runners[-1]["blob"]:
                _learned[log_runners[-1]["blob"]] = name
    elif 'msg="Load failed"' in msg and log_runners:
        log_runners.pop()
    elif 'msg="loaded runners"' in msg:
        c = re.search(r"count=(\d+)", msg)
        if c:
            log_runners = log_runners[-int(c.group(1)):] if int(c.group(1)) else []


def guess_runner(nctx, task):
    """Passenden Runner für eine neue Anfrage raten: gleiche Kontextgröße, Task-Nummern laufen hoch."""
    cand = [r for r in log_runners if r["nctx"] == nctx] or log_runners
    if not cand:
        return None
    below = [r for r in cand if r["last_task"] < task]
    r = max(below, key=lambda r: r["last_task"]) if below else min(cand, key=lambda r: r["last_task"])
    r["last_task"] = task
    return r


def model_of(sid, task, live, is_new):
    """Modell einer Anfrage. Wird beim Start ("new prompt") einmal festgelegt und dann beibehalten,
    weil (slot-id, task) bei mehreren Runnern nacheinander mehrfach vorkommen kann."""
    key = (sid, task)
    if key in assigned:
        return assigned[key]
    m = None
    if live:
        if is_new or key not in task_model:
            if time.time() - _last_poll > (0.05 if is_new else 0.2):  # frisch nachfragen (gedrosselt)
                poll_slots()
        m = task_model.get(key)
        if m is not None and m not in {r["name"] for r in runners}:  # Mapping auf entladenes Modell verwerfen
            m = None
        if m is None and len(runners) == 1:
            m = runners[0]["name"]
    m = m or guess_model.get(key) or "?"
    if is_new:
        assigned[key] = m
    return m


def slot(model, i):
    return slots.setdefault((model, i), {"state": "idle", "task": None, "ts": 0})


def handle(raw):
    m = RE_LINE.match(raw)
    if not m:
        return
    ts, line = float(m.group(1)), m.group(2)
    live = ts > START - 5
    if "llama-server" in line or "loaded runners" in line or "Load failed" in line or "template selection" in line:
        track_runner(line)
        return
    if not line.startswith("slot"):
        return
    m = RE_ID.search(line)
    if not m:
        return
    sid, task = int(m.group(1)), int(m.group(2))
    if task < 0:
        return
    rest = line[m.end():].lstrip(" |")
    if not any(r.search(rest) for r in RE_SLOTLINE):
        return
    key = (sid, task)

    if (g := RE_NEW.search(rest)) and key not in guess_model:
        r = guess_runner(int(g.group(1)), task)
        if r:
            guess_model[key] = r["name"]
    model = model_of(sid, task, live, bool(g))
    if g and model != "?":  # Task-Zähler des Runners mitführen, auch wenn /slots die Zuordnung lieferte
        for r in reversed(log_runners):
            if r["name"] == model:
                r["last_task"] = max(r["last_task"], task)
                break
    s = slot(model, sid)
    pend = lambda: pending.setdefault(key, {"slot": sid, "model": model})

    if g:
        pend()["prompt"] = int(g.group(2))
        s.update(state="prefill", task=task, prompt=int(g.group(2)), pp_prog=0.0,
                 pp_tps=None, ts=ts, n_gen=0, tg=None, tg3=None)
    elif RE_INIT.search(rest):
        s.update(state="gen", task=task, n_gen=0, tg=None, tg3=None, ts=ts)
    elif (g := RE_PP.search(rest)):
        s.update(state="prefill", task=task, pp_prog=float(g.group(2)), pp_tps=float(g.group(3)), ts=ts)
    elif (g := RE_GEN.search(rest)):
        s.update(state="gen", task=task, n_gen=int(g.group(1)), tg=float(g.group(2)), tg3=float(g.group(3)), ts=ts)
    elif (g := RE_PEVAL.search(rest)):
        pend()["pp"] = (int(g.group(2)), float(g.group(3)))
    elif (g := RE_EVAL.search(rest)):
        pend()["gen"] = (int(g.group(2)), float(g.group(3)), float(g.group(1)))
    elif (g := RE_DRAFT.search(rest)):
        pend()["draft"] = float(g.group(1))
    elif RE_STOP.search(rest):
        info = pending.pop(key, {"slot": sid, "model": model})
        info["task"], info["time"] = task, time.strftime("%H:%M:%S", time.localtime(ts))
        if "gen" in info:
            count_today(info, ts)
        done.appendleft(info)
        guess_model.pop(key, None)
        assigned.pop(key, None)
        s.update(state="idle", task=None, ts=ts)


def count_today(info, ts):
    """Anfrage in die Tagessumme aufnehmen (setzt sich um Mitternacht zurück)."""
    date = time.strftime("%Y-%m-%d", time.localtime(ts))
    if date != today["date"]:
        if date < today["date"]:
            return
        today.update(date=date, n=0, eur=0.0, unpriced=0, **{"in": 0, "out": 0})
    tin = info.get("prompt") or (info["pp"][0] if "pp" in info else 0)
    tout = info["gen"][0]
    today["n"] += 1; today["in"] += tin; today["out"] += tout
    price = price_of(info["model"])
    if price:
        info["eur"] = (tin * price[0] + tout * price[1]) / 1e6
        today["eur"] += info["eur"]
    else:
        today["unpriced"] += 1


model_gb = 0.0  # Speicher der geladenen Modelle laut `ollama ps`


def model_name():
    global model_gb
    try:
        out = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=3).stdout.splitlines()
        rows = [l.split() for l in out[1:] if l.strip()]
    except Exception:
        return "?"
    model_gb = sum(float(r[2]) * (1 / 1024 if r[3] == "MB" else 1) for r in rows if len(r) > 3)
    return ", ".join(r[0] for r in rows) or "kein Modell geladen"


DONE_ROWS = 5
W = 64  # Breite der Anzeige


def render(model, error=None, notice=None):
    now = time.time()
    o = common.system_header(model, model_gb)
    prices = [f"{short(r['name'])} {p[0]:g}/{p[1]:g}" for r in runners if (p := price_of(r["name"]))]
    pl = f"API €/1M In/Out: {' · '.join(prices) if prices else 'nicht hinterlegt (PRICES)'}"
    o.append(f"{DIM}{pl if len(pl) <= W else pl[:W - 1] + '…'}{RST}")
    if error:
        o.append(f"{RED}Journal: {error}{RST}")
    if notice:
        o.append(f"{YEL}{notice}{RST}")
    o.append("")

    # --- Slots: feste Zeilenzahl, feste Spalten ---
    o.append(f"{BOLD}{'Modell':<14}{'S':<2}{'Status':<8}{'t/s':>7}{'Ø t/s':>7}{'Tok.':>8}  {'Prefill':<15}{RST}")
    o.append("─" * W)
    total3 = total = eur_h = 0.0
    active = 0
    keys = [(r["name"], i) for r in runners for i in range(r["np"])]
    keys += sorted(k for k in slots if k not in keys and slots[k]["state"] != "idle"
                   and now - slots[k]["ts"] < STALE_S)  # z. B. "?"
    for key in keys:
        s = slots.get(key, {"state": "idle", "ts": 0})
        # Prefill großer Prompts kann lange ohne Logzeile laufen; "stop processing" setzt sicher auf idle
        st = s["state"] if now - s["ts"] < (STALE_S if s["state"] == "gen" else 600) else "idle"
        if st == "gen":
            active += 1
            if s["tg3"] is None:  # Generierung läuft, erste Messung (nach ~3 s) steht noch aus
                row = f"{GRN}{'gen':<8}{'…':>7}{RST}{'…':>7}{'…':>8}  {'':<15}"
            else:
                total3 += s["tg3"]; total += s["tg"]
                if (p := price_of(key[0])):
                    eur_h += s["tg3"] * 3600 / 1e6 * p[1]
                row = f"{GRN}{'gen':<8}{s['tg3']:>7.1f}{RST}{s['tg']:>7.1f}{s['n_gen']:>8}  {'':<15}"
        elif st == "prefill":
            active += 1
            pr, tps = s.get("pp_prog", 0), s.get("pp_tps")
            prog = f"{bar(pr)}{pr*100:>4.0f}%" if tps is not None else f"{'läuft …':<15}"
            row = f"{YEL}{'prefill':<8}{(f'{tps:.0f}' if tps is not None else '…'):>7}{RST}{'–':>7}" \
                  f"{s.get('prompt', 0):>8}  {YEL}{prog}{RST}"
        else:
            row = f"{DIM}{'idle':<8}{'–':>7}{'–':>7}{'–':>8}  {'':<15}{RST}"
        o.append(f"{short(key[0]):<14}{key[1]:<2}{row}")
    if not keys:
        o.append(f"{DIM}kein Modell geladen{RST}")
    o.append("─" * W)
    o.append(f"{BOLD}{'Σ':<16}{f'{active} aktiv':<8}{total3:>7.1f}{total:>7.1f}{RST}")
    d = today if today["date"] == time.strftime("%Y-%m-%d") else {"n": 0, "in": 0, "out": 0, "eur": 0.0, "unpriced": 0}
    o.append(f"API-Gegenwert jetzt {CYN}{eur(eur_h):>9}/h{RST}   {DIM}heute {tok(d['in'])} In · {tok(d['out'])} Out{RST}")
    extra = f"  {YEL}{d['unpriced']} o. Preis{RST}" if d["unpriced"] else ""
    o.append(f"API-Kosten heute    {CYN}{BOLD}{eur(d['eur']):>9}{RST}  {d['n']} Anfr.{extra}")
    o.append("")

    # --- Abgeschlossene Anfragen: immer DONE_ROWS Zeilen ---
    o.append(f"{BOLD}{'Zeit':<9}{'Modell':<14}{'S':<2}{'Prompt':>6}{'PP/s':>6}{'Out':>6}{'t/s':>6}{'Dr.':>5}{'Preis':>9}{RST}")
    o.append("─" * W)
    rows = list(done)[:DONE_ROWS]
    for d in rows:
        pp = d.get("pp"); g = d.get("gen")
        dr = f"{d['draft']*100:.0f}%" if "draft" in d else "–"
        o.append(f"{d['time']:<9}{short(d.get('model', '?')):<14}{d['slot']:<2}"
                 f"{(pp[0] if pp else '–'):>6}{(f'{pp[1]:.0f}' if pp else '–'):>6}"
                 f"{(g[0] if g else '–'):>6}{(f'{g[1]:.1f}' if g else '–'):>6}"
                 f"{dr:>5}"
                 f"{(eur(d['eur']) if 'eur' in d else '–'):>9}")
    for _ in range(DONE_ROWS - len(rows)):
        o.append(f"{DIM}{'':<9}{'·':<14}{'·':<2}{'·':>6}{'·':>6}{'·':>6}{'·':>6}{'·':>5}{'·':>9}{RST}")

    # Dezent abgesetzt ganz unten: nur die zwei Wechsel-Tastenkombinationen.
    o.append("")
    o.append(common.control_hint())

    # an Ort und Stelle überschreiben statt Bildschirm löschen -> kein Flackern
    frame = common.subdued_frame(o)
    sys.stdout.write("\033[H" + "\033[K\n".join(frame) + "\033[K\n\033[0m\033[J")
    sys.stdout.flush()


class OllamaBackend:
    """Ollama-Log gesammelt und über die gemeinsame Backend-Schnittstelle."""

    name = "ollama"

    def __init__(self):
        self.lines = queue.Queue()
        self.procs = []
        self.model = "?"
        self.last_model = 0.0
        self.error = None
        self.reader_thread = None
        self.notice = None

    def start(self):
        """Journal-Rückblick und Live-Follow starten."""
        self.error = None

        def jc(*args):
            return subprocess.Popen(
                ["journalctl", "-u", "ollama", "-o", "short-unix", "--no-pager", *args],
                stdout=subprocess.PIPE,
                text=True,
                bufsize=1,
                encoding="utf-8",
                errors="replace",
            )

        def reader():
            try:
                process = jc("--since", "yesterday", "--show-cursor")
                self.procs.append(process)
                cursor = None
                for line in process.stdout:
                    if line.startswith("-- cursor: "):
                        cursor = line[11:].strip()
                    else:
                        self.lines.put(line)
                process = jc(
                    "-f",
                    *(["--after-cursor", cursor] if cursor else ["-n", "0"]),
                )
                self.procs.append(process)
                for line in process.stdout:
                    self.lines.put(line)
            except Exception as error:
                self.error = f"journalctl konnte nicht gestartet werden: {error}"
            finally:
                self.lines.put(None)

        self.reader_thread = threading.Thread(target=reader, daemon=True)
        self.reader_thread.start()
        set_runners(find_runners())
        poll_slots()
        self.model = model_name()
        self.last_model = time.time()

    def poll(self):
        """Vorhandene Logzeilen verarbeiten und periodische Metadaten aktualisieren."""
        if self.error:
            return
        # Pro Zyklus eine Obergrenze, damit ein sehr großes Log nicht endlos
        # alle Renderschleifen blockiert.
        for _ in range(1000):
            try:
                line = self.lines.get_nowait()
            except queue.Empty:
                break
            if line is None:
                self.error = (
                    "journalctl beendet – keine Berechtigung? Ggf. mit sudo starten "
                    "oder Nutzer zur Gruppe systemd-journal hinzufügen."
                )
                return
            handle(line.rstrip("\n"))
        now = time.time()
        if now - self.last_model > 15:
            self.model = model_name()
            self.last_model = now
            set_runners(find_runners())
        if now - _last_poll > 1:
            poll_slots()

    def render(self):
        render(self.model, self.error, self.notice)

    def close(self):
        for process in self.procs:
            if process.poll() is None:
                process.terminate()

    @property
    def failed(self):
        return self.error is not None
