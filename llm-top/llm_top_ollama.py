#!/usr/bin/env python3
"""Ollama-Backend für llm-top: Token-Raten aus den llama-server-Logs.

Liest `journalctl -fu ollama` seit dem aktuellen PGX-Boot und zeigt pro Modell und Slot (parallele Anfrage):
  - Prefill (Prompt-Verarbeitung) mit Fortschritt und t/s
  - Generierung: aktuelle t/s (letzte 3 s) und Durchschnitt
  - Summe aller Slots = Gesamtdurchsatz der Maschine
und darunter die zuletzt abgeschlossenen Anfragen, jeweils mit dem Preis, den dieselben
Tokens bei einem Cloud-API-Anbieter kosten würden (Preise in PRICES), plus die API-Kosten von heute.
Die Langzeitstatistik ist eine bekannte Teilsumme und kein vollständiger historischer PGX-Wert.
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

def blank_usage():
    """Leere Zähler für eine Request- oder Zeitraumauswertung."""
    return common.empty_usage()


slots = {}            # (modell, slot-id) -> dict
done = deque(maxlen=8)
pending = {}          # (slot-id, task) -> dict mit Abschlusswerten
request_serial = {}   # (slot-id, task) -> fortlaufende Request-Lifecycle-ID
seen_completions = set()  # (slot, task, Lifecycle, Zeit, Tokens)
completed_at = {}     # (slot-id, task) -> Zeitstempel des letzten Stopps
# Nur ein begrenzter Überlappungspuffer: Dadurch können auch doppelte
# Runner-/Progress-Zeilen den Parserzustand nicht erneut verändern.
seen_lines = set()
seen_line_order = deque()
LINE_CACHE_SIZE = 4096
today = dict(blank_usage(), date=time.strftime("%Y-%m-%d"))
START = time.time()
history = {
    "total": blank_usage(), "models": {}, "days": {},
    "boot": common.boot_time(), "first": None, "last": None,
    "journal_first": None, "journal_last": None, "errors": 0,
}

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
_history_offline = False


def api(path, body=None):
    req = urllib.request.Request("http://127.0.0.1:11434" + path, data=json.dumps(body).encode() if body else None)
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.load(resp)


def blob_names(use_api=True):
    """Ordnet Modelldateien (Blobs) ihren Ollama-Namen zu.

    Bei der historischen Auswertung wird bewusst nur auf Manifeste und die
    im Journal gelernten Namen zurückgegriffen. So werden keine laufenden
    Modelle oder API-Anfragen für die Langzeitstatistik benötigt.
    """
    names = {}
    if use_api:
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
    if _history_offline:
        return _blob_names.get(blob, "?")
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
            name = base_name(m.group(1))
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
    current = pending.get(key)
    current_model = current.get("model") if current is not None else None
    # Eine bereits bekannte Pending-Zuordnung ist für Folgezeilen verbindlich.
    # So kann eine späte /slots-Abfrage das Modell nicht wieder auf "?" setzen.
    if not is_new and current_model not in (None, "?"):
        return current_model
    assigned_model = assigned.get(key)
    if is_new:
        # Ein neuer Prompt ist ein neuer Lebenszyklus. Alte Zuordnungen
        # desselben Slot-/Task-Paares dürfen nicht auf ihn wandern.
        assigned.pop(key, None)
        task_model.pop(key, None)
        assigned_model = None
    if not is_new and assigned_model not in (None, "?"):
        m = assigned_model
    else:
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
        m = m or guess_model.get(key) or (
            current_model if current_model not in (None, "?") else
            assigned_model if assigned_model not in (None, "?") else "?"
        )
        # Auch eine erst später bekannte Zuordnung wird dauerhaft für diesen
        # Request gespeichert. Unbekannt bleibt sie nur solange unbekannt.
        if m != "?" or is_new:
            assigned[key] = m
    # Auch eine erst nach dem ersten Progress bekannt gewordene Zuordnung
    # gehört zum vorhandenen Request und nicht nur zum nächsten Slot-Eintrag.
    if current is not None and current_model in (None, "?") and m != "?":
        current["model"] = m
    return m


def slot(model, i):
    return slots.setdefault((model, i), {"state": "idle", "task": None, "ts": 0})


def _finish_pending(key, ts):
    """Einen ohne Stop endenden Request als unvollständig bilanzieren.

    Beim Wechsel derselben Slot-/Task-ID oder am Ende einer isolierten
    Journal-Auswertung dürfen bekannte Tokenzahlen nicht einfach verloren gehen.
    Der Request erhält bewusst kein EUR-Gegenwert, da sein Ende unbekannt ist.
    """
    info = pending.pop(key, None)
    if info is None:
        return
    info["incomplete"] = True
    info["task"] = key[1]
    start = info.get("start", ts)
    info["time"] = time.strftime("%H:%M:%S", time.localtime(start))
    count_today(info, start)
    done.appendleft(info)
    guess_model.pop(key, None)
    assigned.pop(key, None)


def note_journal(ts):
    """Zeitliche Abdeckung des gelesenen Journalabschnitts märken."""
    history["journal_first"] = (
        ts if history["journal_first"] is None
        else min(history["journal_first"], ts)
    )
    history["journal_last"] = (
        ts if history["journal_last"] is None
        else max(history["journal_last"], ts)
    )


def _duplicate_line(raw, key=None, serial=None):
    """Erkenne identische Journalzeilen aus Baseline und Follow.

    Slot-Folgezellen erhalten die Lifecycle-ID; identische Nachrichten in einem
    neu startenden Request bleiben dadurch unterscheidbar. Startzeilen werden
    vor dem Lifecycle-Wechsel geprüft. Ein späterer Prompt mit neuem Zeitstempel
    darf dieselbe Nachricht wiederverwenden; eine exakte Cursor-Wiederholung
    wird verworfen. Der Puffer bleibt bewusst begrenzt: Nur eine kurze
    Cursor-Überschneidung soll erkannt werden.
    """
    item = (key, serial, raw)
    if item in seen_lines:
        return True
    seen_lines.add(item)
    seen_line_order.append(item)
    while len(seen_line_order) > LINE_CACHE_SIZE:
        seen_lines.discard(seen_line_order.popleft())
    return False


def handle(raw):
    raw = raw.rstrip("\n")
    m = RE_LINE.match(raw)
    if not m:
        return
    ts, line = float(m.group(1)), m.group(2)
    note_journal(ts)
    live = ts > START - 5
    if "llama-server" in line or "loaded runners" in line or "Load failed" in line or "template selection" in line:
        if not _duplicate_line(raw):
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
    # Die Slot-Zeile muss vor der Duplikatprüfung ihren Request-Schlüssel
    # bekommen. Sonst würden identische Nachrichten verschiedener Lebenszyklen
    # miteinander verwechselt.
    key = (sid, task)
    g = RE_NEW.search(rest)
    current = pending.get(key)
    last_done = completed_at.get(key)

    # Nach einem Stop gehören keine Nicht-Startzeilen mehr zum Request. Das
    # verhindert Phantom-Pending-Einträge durch verspätete Journalzeilen.
    # Ein neuer Prompt darf dagegen die Task-ID mit demselben Slot wiederverwenden.
    if last_done is not None:
        if not g or ts < last_done:
            return

    # Eine alte Zeile darf einen neueren Request nicht überschreiben. Das
    # gilt auch für Folgezellen, nicht nur für den Start des Requests.
    if current is not None and ts < current.get("start", float("-inf")):
        return

    serial = request_serial.get(key, 0)
    new_request = False
    if g:
        prompt = int(g.group(2))
        # Dieselbe Startzeile während des offenen Requests ist eine
        # Cursor-/Format-Überschneidung, kein neuer Request.
        if (
            current is not None
            and ts == current.get("start")
            and current.get("prompt") == prompt
        ):
            return
        # Auch Startzeilen aus einer Cursor-Überschneidung dürfen nicht erneut
        # einen Request erzeugen. Ein Prompt nach einem Stop mit einem neueren
        # Zeitstempel ist dagegen ausdrücklich ein neuer Lebenszyklus. Bei
        # völlig identischen Zeitstempeln ist eine Wiederholung nicht von einem
        # neuen Request unterscheidbar; dann wird sicherheitshalber
        # dedupliziert.
        # Startzeilen werden lifecycle-unabhängig zwischengespeichert: Der
        # Cursor liefert sie nach einem bereits gelesenen Request erneut.
        duplicate_start = _duplicate_line(raw, key)
        new_after_stop = (
            current is None and last_done is not None and ts > last_done
        )
        if duplicate_start and not new_after_stop:
            return
        new_request = True
    elif _duplicate_line(raw, key, serial):
        return

    if new_request:
        if current is not None:
            _finish_pending(key, ts)
        completed_at.pop(key, None)
        # Auch die Runner-Heuristik muss mit dem alten Lebenszyklus enden.
        # Die Lifecycle-ID verhindert, dass identische Stop-Werte des alten
        # Requests den neuen Request fälschlich als Duplikat verwerfen.
        request_serial[key] = serial + 1
        serial = request_serial[key]
        # Stop-Tupel gehören zum jeweils aktuellen Lebenszyklus. Alte Einträge
        # dieses Slot-/Task-Paares sind danach nutzlos und würde der Cache sonst
        # über die gesamte PGX-Laufzeit wachsen lassen.
        seen_completions.difference_update(
            item for item in list(seen_completions)
            if item[0] == sid and item[1] == task
        )
        task_model.pop(key, None)
        guess_model.pop(key, None)
        assigned.pop(key, None)

    if g and key not in guess_model:
        r = guess_runner(int(g.group(1)), task)
        if r:
            guess_model[key] = r["name"]
    model = model_of(sid, task, live, new_request)
    if g and model != "?":  # Task-Zähler des Runners mitführen, auch wenn /slots die Zuordnung lieferte
        for r in reversed(log_runners):
            if r["name"] == model:
                r["last_task"] = max(r["last_task"], task)
                break
    s = slot(model, sid)
    pend = lambda: pending.setdefault(
        key, {"slot": sid, "model": model, "start": ts}
    )

    if g:
        pend().setdefault("start", ts)
        pend()["prompt"] = int(g.group(2))
        s.update(state="prefill", task=task, prompt=int(g.group(2)), pp_prog=0.0,
                 pp_tps=None, ts=ts, n_gen=0, tg=None, tg3=None)
    elif RE_INIT.search(rest):
        s.update(state="gen", task=task, n_gen=0, tg=None, tg3=None, ts=ts)
    elif (g := RE_PP.search(rest)):
        s.update(state="prefill", task=task, pp_prog=float(g.group(2)), pp_tps=float(g.group(3)), ts=ts)
        # Auch ohne abschließende Eval-Zeile sind die progress-Werte bekannt.
        # Sie werden getrennt von den finalen Werten gespeichert und später nur
        # verwendet, wenn kein finaler Wert vorhanden ist.
        info = pend()
        info["pp_progress"] = max(info.get("pp_progress", 0), int(g.group(1)))
    elif (g := RE_GEN.search(rest)):
        s.update(state="gen", task=task, n_gen=int(g.group(1)), tg=float(g.group(2)), tg3=float(g.group(3)), ts=ts)
        info = pend()
        info["gen_progress"] = max(info.get("gen_progress", 0), int(g.group(1)))
    elif (g := RE_PEVAL.search(rest)):
        pend()["pp"] = (int(g.group(2)), float(g.group(3)))
    elif (g := RE_EVAL.search(rest)):
        pend()["gen"] = (int(g.group(2)), float(g.group(3)), float(g.group(1)))
    elif (g := RE_DRAFT.search(rest)):
        pend()["draft"] = float(g.group(1))
    elif (stop := RE_STOP.search(rest)):
        completion = (sid, task, serial, ts, int(stop.group(1)))
        if completion in seen_completions:
            # Ein doppelt gelesener Stop darf weder einen neuen Pending-Eintrag
            # löschen noch einen neueren Slot-Zustand verändern.
            return
        if current is not None and ts < current.get("start", float("-inf")):
            return
        seen_completions.add(completion)
        info = pending.pop(key, {"slot": sid, "model": model, "start": ts})
        info["task"], info["time"] = task, time.strftime("%H:%M:%S", time.localtime(ts))
        completed_at[key] = ts
        # Jeder Stop ist ein abgeschlossener Request-Lebenszyklus – auch ohne
        # eval-Zeile (Prefill-only oder Abbruch). Bekannte Tokens bleiben erhalten,
        # während request_usage() fehlende Werte als unvollständig markiert.
        count_today(info, ts)
        done.appendleft(info)
        guess_model.pop(key, None)
        assigned.pop(key, None)
        s.update(state="idle", task=None, ts=ts)


def request_tokens(info):
    """Prompt-/Generierungstokens und Vollständigkeitsmerkmal einer Anfrage.

    Progress-Zeilen liefern weiterhin bekannte Tokenwerte für einen Request,
    dessen Ende oder finale Auswertung fehlt. Finale Eval-Werte haben Vorrang
    vor anfänglichen Prompt-Werten und Progress-Werten. Nur `prompt`/`pp` und
    `gen` gelten als vollständige Tokenangaben; Progress-Werte allein verändern
    diesen Vollständigkeitsstatus nicht.
    """
    has_prompt = "prompt" in info or "pp" in info
    if "pp" in info:
        tin = info["pp"][0]
    elif "prompt" in info:
        tin = info["prompt"]
    else:
        tin = info.get("pp_progress", 0)
    tout = info["gen"][0] if "gen" in info else info.get("gen_progress", 0)
    incomplete = bool(info.get("incomplete")) or not has_prompt or "gen" not in info
    return tin, tout, incomplete


def request_usage(info):
    """Zähler und bekannten EUR-Gegenwert einer einzelnen Ollama-Anfrage."""
    model = base_name(str(info.get("model") or "?"))
    tin, tout, incomplete = request_tokens(info)
    usage = common.empty_usage()
    usage.update(n=1, **{"in": tin, "out": tout})
    if model == "?":
        usage["unknown"] = 1
    price = price_of(model)
    cost = None
    # Fehlt eine Tokenangabe, ist auch der bekannte Teil nicht als voller
    # API-Gegenwert ausweisbar. Die bekannten Tokens bleiben in der Statistik.
    if price is not None and not incomplete:
        cost = (tin * price[0] + tout * price[1]) / 1e6
    if cost is None:
        usage["unpriced"] = 1
    else:
        usage["eur"] = cost
    if incomplete:
        usage["incomplete"] = 1
    return usage, cost


def record_history(info, ts, date, usage=None, cost=None):
    """Eine Anfrage in Tages-, Modell- und Gesamtsumme bilanzen."""
    if usage is None:
        usage, cost = request_usage(info)
    if cost is not None:
        info["eur"] = cost
    model = base_name(str(info.get("model") or "?"))
    buckets = (
        history["total"],
        history["models"].setdefault(model, common.empty_usage()),
        history["days"].setdefault(date, common.empty_usage()),
    )
    for bucket in buckets:
        common.add_usage(bucket, usage)
    history["first"] = ts if history["first"] is None else min(history["first"], ts)
    history["last"] = ts if history["last"] is None else max(history["last"], ts)


def count_today(info, ts):
    """Eine abgeschlossene Anfrage genau einmal in Tag und Historie bilanzieren."""
    usage, cost = request_usage(info)
    if cost is not None:
        info["eur"] = cost
    date = time.strftime("%Y-%m-%d", time.localtime(ts))
    # Live- und Rückblick verwenden denselben Parser und denselben Pfad.
    # Der Tageswert wird aus dem History-Tagesbucket abgeleitet, nicht separat
    # um Mitternacht zurückgesetzt.
    record_history(info, ts, date, usage=usage, cost=cost)
    current_date = time.strftime("%Y-%m-%d")
    if date == current_date:
        today.clear()
        today.update(history["days"][date])
        today["date"] = date


def _reset_history_parser():
    """Den globalen Parser für eine isolierte vollständige Journalauswertung setzen."""
    global slots, done, pending, request_serial, seen_completions, completed_at
    global seen_lines, seen_line_order, today, runners, log_runners
    global task_model, guess_model, assigned, _blob_names, _learned
    global _last_poll, history, START, _history_offline
    slots = {}
    done = deque(maxlen=8)
    pending = {}
    request_serial = {}
    seen_completions = set()
    completed_at = {}
    seen_lines = set()
    seen_line_order = deque()
    today = dict(blank_usage(), date=time.strftime("%Y-%m-%d"))
    runners = []
    log_runners = []
    task_model = {}
    guess_model = {}
    assigned = {}
    _blob_names = {}
    _learned = {}
    _last_poll = 0.0
    history = {
        "total": blank_usage(), "models": {}, "days": {},
        "boot": common.boot_time(), "first": None, "last": None,
        "journal_first": None, "journal_last": None, "errors": 0,
    }
    # Alle Journalzeilen sind historisch; dadurch werden keine /slots-Abfragen
    # des laufenden Backends für die Langzeitstatistik verwendet.
    START = float("inf")
    _history_offline = True


def collect_history():
    """Das Ollama-Journal des aktuellen PGX-Boots zur Langzeitstatistik lesen.

    Diese Funktion verändert den Parserzustand und ist für einen separaten
    Prozess beziehungsweise einen one-shot Statistiklauf gedacht. Ältere Boots
    werden nicht als aktuelle PGX-Laufzeit übernommen.
    """
    _reset_history_parser()
    boot = common.boot_time()
    history["boot"] = boot
    _blob_names.update(blob_names(use_api=False))
    _blob_names["_t"] = time.time()
    command = ["journalctl", "-u", "ollama", "-o", "short-unix", "--no-pager"]
    if boot is not None:
        command += ["--since", f"@{boot}"]
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    try:
        for line in process.stdout:
            match = RE_LINE.match(line)
            if match and boot is not None and float(match.group(1)) < boot:
                continue
            try:
                handle(line.rstrip("\n"))
            except Exception:
                history["errors"] += 1
    finally:
        process.stdout.close()
        returncode = process.wait()
    if returncode:
        raise RuntimeError(f"journalctl endete mit Exit {returncode}")
    # Auch Requests ohne Stop im gelesenen Journalabschnitt haben bekannte
    # Tokenwerte. Sie werden als unvollständig übernommen, aber nicht bewertet.
    for key in list(pending):
        _finish_pending(key, history["journal_last"] or time.time())
    return history


def _history_main():
    """JSON-Schnittstelle für die asynchrone Auswertung im Monitor."""
    try:
        result = collect_history()
    except Exception as error:
        print(json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False))
        return 1
    print(json.dumps({"ok": True, "history": result}, ensure_ascii=False))
    return 0


class HistoryCollector:
    """Ollama-Journal in einem separaten Prozess ohne Live-Parser auswerten."""

    def __init__(self):
        self.result = common.load_current_state("ollama-history")
        self.fresh = False
        self.error = None
        self.process = None
        self.thread = None
        self.last_start = 0.0
        self._lock = threading.Lock()

    def current(self):
        """Frisch gelesene Werte vor dem persistent gespeicherten Stand zeigen."""
        if self.fresh:
            return self.result
        return common.load_current_state("ollama-history") or self.result

    def start(self):
        """Journal höchstens einmal pro Minute im Hintergrund aktualisieren."""
        now = time.time()
        if self.thread is not None and self.thread.is_alive():
            return
        if self.thread is not None and now - self.last_start < 60:
            return
        self.last_start = now
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            process = subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), "--history"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            with self._lock:
                self.process = process
            output, error_output = process.communicate()
            data = json.loads(output)
            if process.returncode or not data.get("ok"):
                raise RuntimeError(
                    data.get("error") or error_output.strip()
                    or f"History-Prozess Exit {process.returncode}"
                )
            self.result = data["history"]
            self.fresh = True
            common.save_state("ollama-history", self.result)
            self.error = None
        except Exception as error:
            self.error = str(error)
        finally:
            with self._lock:
                self.process = None

    def close(self):
        with self._lock:
            process = self.process
        if process is not None and process.poll() is None:
            process.terminate()


_history_collector = None


def history_collector():
    """Einen prozessweiten Collector für beide Backend-Ansichten bereitstellen."""
    global _history_collector
    if _history_collector is None:
        _history_collector = HistoryCollector()
    return _history_collector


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


def render(
    model, error=None, notice=None, ollama_history=None,
    vllm_history=None, history_loading=False,
):
    now = time.time()
    if ollama_history is None:
        ollama_history = history if not history_loading else {}
    if vllm_history is None:
        vllm_history = common.load_current_state("vllm-history")
    o = common.system_header(model, model_gb)
    prices = [f"{short(r['name'])} {p[0]:g}/{p[1]:g}" for r in runners if (p := price_of(r["name"]))]
    pl = f"API €/1M In/Out: {' · '.join(prices) if prices else 'nicht hinterlegt (PRICES)'}"
    o.append(pl if len(pl) <= W else pl[:W - 1] + '…')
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
            row = f"{'idle':<8}{'–':>7}{'–':>7}{'–':>8}  {'':<15}"
        o.append(f"{short(key[0]):<14}{key[1]:<2}{row}")
    if not keys:
        o.append("kein Modell geladen")
    o.append("─" * W)
    o.append(f"{BOLD}{'Σ':<16}{f'{active} aktiv':<8}{total3:>7.1f}{total:>7.1f}{RST}")
    current_date = time.strftime("%Y-%m-%d")
    daily_history = ollama_history if isinstance(ollama_history, dict) else {}
    days = daily_history.get("days") or {}
    d = days.get(current_date, blank_usage())
    o.append(f"API-Gegenwert jetzt {CYN}{eur(eur_h):>9}/h{RST}   heute {tok(d['in'])} In · {tok(d['out'])} Out")
    notes = common.usage_notes(d)
    extra = f"  {YEL}{notes}{RST}" if notes else ""
    o.append(f"API-Kosten heute    {CYN}{BOLD}{eur(d['eur']):>9}{RST}  {d['n']} Anfr.{extra}")
    o.append("")

    # --- Abgeschlossene Anfragen: immer DONE_ROWS Zeilen ---
    o.append(f"{BOLD}{'Zeit':<9}{'Modell':<14}{'S':<2}{'Prompt':>6}{'PP/s':>6}{'Out':>6}{'t/s':>6}{'Dr.':>5}{'Preis':>9}{RST}")
    o.append("─" * W)
    rows = list(done)[:DONE_ROWS]
    for d in rows:
        pp = d.get("pp"); g = d.get("gen")
        pp_tokens = pp[0] if pp else d.get("prompt", d.get("pp_progress"))
        pp_rate = pp[1] if pp else None
        gen_tokens = g[0] if g else d.get("gen_progress")
        gen_rate = g[1] if g else None
        dr = f"{d['draft']*100:.0f}%" if "draft" in d else "–"
        o.append(f"{d['time']:<9}{short(d.get('model', '?')):<14}{d['slot']:<2}"
                 f"{(pp_tokens if pp_tokens is not None else '–'):>6}"
                 f"{(f'{pp_rate:.0f}' if pp_rate is not None else '–'):>6}"
                 f"{(gen_tokens if gen_tokens is not None else '–'):>6}"
                 f"{(f'{gen_rate:.1f}' if gen_rate is not None else '–'):>6}"
                 f"{dr:>5}"
                 f"{(eur(d['eur']) if 'eur' in d else '–'):>9}")
    for _ in range(DONE_ROWS - len(rows)):
        o.append(f"{'':<9}{'·':<14}{'·':<2}{'·':>6}{'·':>6}{'·':>6}{'·':>6}{'·':>5}{'·':>9}")

    o.append("")
    o.append(f"{BOLD}Kostenstatistik (aktueller PGX-Boot){RST}")
    if history_loading:
        o.append("Ollama-Journal wird für die PGX-Langzeitstatistik gelesen …")
    else:
        o.extend(common.history_summary(
            ollama_history, vllm_history, details=True
        ))
    # Dezent abgesetzt ganz unten: nur die zwei Wechsel-Tastenkombinationen.
    o.append("")
    o.append(common.control_hint())

    # an Ort und Stelle überschreiben statt Bildschirm löschen -> kein Flackern
    sys.stdout.write("\033[H" + "\033[K\n".join(o) + "\033[K\n\033[0m\033[J")
    sys.stdout.flush()


class OllamaBackend:
    """Ollama-Log gesammelt und über die gemeinsame Backend-Schnittstelle."""

    name = "ollama"

    def __init__(self):
        self.lines = queue.Queue()
        self.procs = []
        self.model = "?"
        self.last_model = 0.0
        self.last_history_save = 0.0
        self.error = None
        self.reader_thread = None
        self.ready = threading.Event()
        self.notice = None

    def start(self):
        """Aktuellen Boot zurücklesen und anschließend Live-Follow starten."""
        global START
        _reset_history_parser()
        _blob_names.update(blob_names(use_api=False))
        _blob_names["_t"] = time.time()
        self.error = None
        self.ready.clear()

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
            global START, _history_offline
            try:
                boot = common.boot_time()
                initial_args = ["--since", f"@{boot}"] if boot is not None else []
                process = jc(*initial_args, "--show-cursor")
                self.procs.append(process)
                cursor = None
                for line in process.stdout:
                    if line.startswith("-- cursor: "):
                        cursor = line[11:].strip()
                    else:
                        try:
                            # Die Baseline wird direkt und vor dem Follow gelesen.
                            # Dadurch können sich Baseline und Live-Werte nicht
                            # durch einen zweiten Journallauf überschneiden.
                            handle(line.rstrip("\n"))
                        except Exception:
                            history["errors"] += 1
                if process.wait():
                    raise RuntimeError("journalctl-Rückblick fehlgeschlagen")

                # Für neue Runner reichen Manifeste und die im Journal gelernten
                # Namen; keine laufende Ollama-API wird für die Historie nötig.
                _blob_names.update(blob_names(use_api=False))
                _blob_names["_t"] = time.time()
                # Die Rückblickphase bleibt offline. Für laufende Runner darf
                # danach wieder die Ollama-API zur Modellauflösung genutzt werden.
                _history_offline = False
                set_runners(find_runners())
                poll_slots()
                START = time.time()
                self.ready.set()
                try:
                    common.save_state("ollama-history", history)
                except OSError:
                    pass

                process = jc(
                    "-f",
                    *(["--after-cursor", cursor] if cursor else ["-n", "0"]),
                )
                self.procs.append(process)
                for line in process.stdout:
                    self.lines.put(line)
            except Exception as error:
                self.error = f"journalctl konnte nicht gestartet werden: {error}"
                self.ready.set()
            finally:
                self.lines.put(None)

        self.reader_thread = threading.Thread(target=reader, daemon=True)
        self.reader_thread.start()
        self.model = model_name()
        self.last_model = time.time()

    def poll(self):
        """Vorhandene Logzeilen verarbeiten und periodische Metadaten aktualisieren."""
        if self.error or not self.ready.is_set():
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
        if now - self.last_history_save >= 5:
            try:
                common.save_state("ollama-history", history)
            except OSError:
                pass
            self.last_history_save = now
        if now - self.last_model > 15:
            self.model = model_name()
            self.last_model = now
            set_runners(find_runners())
        if now - _last_poll > 1:
            poll_slots()

    def render(self):
        ready = self.ready.is_set()
        render(
            self.model, self.error, self.notice,
            ollama_history=history if ready else None,
            vllm_history=common.load_current_state("vllm-history"),
            history_loading=not ready,
        )

    def close(self):
        try:
            common.save_state("ollama-history", history)
        except OSError:
            pass
        for process in self.procs:
            if process.poll() is None:
                process.terminate()

    @property
    def failed(self):
        return self.error is not None


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--history":
        sys.exit(_history_main())
    sys.exit("Verwendung: python3 llm_top_ollama.py --history")
