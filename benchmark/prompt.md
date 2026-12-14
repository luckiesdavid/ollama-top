Schreibe in Python 3 (nur Standardbibliothek) die Funktion

    def find_free_slots(busy, day_start, day_end, min_minutes):

Sie berechnet die freien Zeitfenster eines Tages.

Eingaben:
- busy: Liste von Terminen als Tupel (start, ende), Zeiten als Strings "HH:MM".
  Die Termine können unsortiert sein, sich überlappen, ineinander liegen,
  direkt aneinanderstoßen oder ganz bzw. teilweise außerhalb des Tages liegen.
- day_start, day_end: Beginn und Ende des betrachteten Zeitraums, ebenfalls "HH:MM".
- min_minutes: Mindestlänge eines freien Fensters in Minuten (ganze Zahl).

Ausgabe:
- Liste der freien Fenster als Tupel ("HH:MM", "HH:MM"), aufsteigend sortiert,
  nur innerhalb von day_start bis day_end, jeweils mindestens min_minutes lang
  (genau min_minutes zählt mit). Zeiten immer zweistellig, z. B. "08:05".

Regeln:
- Gültige Zeiten: genau zwei Ziffern, Doppelpunkt, zwei Ziffern; 00:00 bis 23:59,
  zusätzlich "24:00" als Tagesende. Alles andere ("9:00", "25:00", "12:60", "24:01") ist ungültig.
- ValueError auslösen bei: ungültiger Zeit, Termin mit ende <= start,
  day_end <= day_start, min_minutes < 1.
- Die übergebene Liste busy darf nicht verändert werden.

Beispiel:
    find_free_slots([("09:00", "10:00"), ("12:00", "13:30")], "08:00", "17:00", 30)
    -> [("08:00", "09:00"), ("10:00", "12:00"), ("13:30", "17:00")]

Antworte ausschließlich mit einem einzigen Python-Codeblock, der die Funktion enthält.
Keine Erklärungen, keine Tests, keine Beispielaufrufe.
