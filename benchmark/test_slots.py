import copy
import pytest
from solution import find_free_slots as f


def test_grundfall():
    assert f([("09:00", "10:00"), ("12:00", "13:30")], "08:00", "17:00", 30) == \
        [("08:00", "09:00"), ("10:00", "12:00"), ("13:30", "17:00")]

def test_unsortiert_und_ueberlappend():
    assert f([("10:00", "11:00"), ("09:00", "10:30"), ("10:45", "12:00")], "09:00", "13:00", 15) == \
        [("12:00", "13:00")]

def test_aneinanderstossend():
    assert f([("09:00", "10:00"), ("10:00", "11:00")], "09:00", "12:00", 1) == [("11:00", "12:00")]

def test_zu_kurze_luecken_fallen_weg():
    assert f([("09:00", "09:50"), ("10:00", "11:00")], "09:00", "11:30", 15) == [("11:00", "11:30")]

def test_genau_min_minutes_zaehlt():
    assert f([("09:00", "09:30")], "08:30", "10:00", 30) == [("08:30", "09:00"), ("09:30", "10:00")]

def test_termine_ragen_ueber_den_tag_hinaus():
    assert f([("07:00", "08:30"), ("16:30", "19:00")], "08:00", "17:00", 30) == [("08:30", "16:30")]

def test_termin_komplett_ausserhalb():
    assert f([("18:00", "19:00")], "08:00", "17:00", 30) == [("08:00", "17:00")]

def test_keine_termine():
    assert f([], "08:00", "17:00", 60) == [("08:00", "17:00")]

def test_komplett_belegt():
    assert f([("07:00", "18:00")], "08:00", "17:00", 1) == []

def test_tagesende_2400():
    assert f([("22:00", "23:00")], "20:00", "24:00", 30) == [("20:00", "22:00"), ("23:00", "24:00")]

def test_verschachtelter_termin():
    assert f([("09:00", "12:00"), ("10:00", "11:00")], "08:00", "13:00", 30) == \
        [("08:00", "09:00"), ("12:00", "13:00")]

def test_eingabe_wird_nicht_veraendert():
    busy = [("12:00", "13:00"), ("09:00", "10:00")]
    vorher = copy.deepcopy(busy)
    f(busy, "08:00", "17:00", 30)
    assert busy == vorher

@pytest.mark.parametrize("busy", [[("10:00", "10:00")], [("11:00", "10:00")]])
def test_ungueltiger_termin(busy):
    with pytest.raises(ValueError):
        f(busy, "08:00", "17:00", 30)

@pytest.mark.parametrize("t", ["9:00", "25:00", "12:60", "ab:cd", "24:01", "", "12:00:00"])
def test_ungueltiges_zeitformat(t):
    with pytest.raises(ValueError):
        f([], t, "17:00", 30)

def test_tagesende_vor_tagesbeginn():
    with pytest.raises(ValueError):
        f([], "17:00", "08:00", 30)

@pytest.mark.parametrize("m", [0, -5])
def test_ungueltige_mindestdauer(m):
    with pytest.raises(ValueError):
        f([], "08:00", "17:00", m)
