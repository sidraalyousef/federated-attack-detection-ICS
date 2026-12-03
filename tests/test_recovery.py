import numpy as np
import pytest

from src.eval.recovery import (alarm_events, attack_gaps, classify_events,
                               false_alarm_breakdown, time_since_attack_end)


def _two_clients():
    # client A: seconds 0-29, attack 5-9; client B: seconds 30-59, attack 50-54
    y = np.zeros(60, dtype=int)
    y[5:10] = 1
    y[50:55] = 1
    g = np.array(["A"] * 30 + ["B"] * 30)
    return y, g


def test_time_since_attack_end_stops_at_client_boundary():
    y, g = _two_clients()
    t = time_since_attack_end(y, g)
    assert np.isinf(t[:5]).all()                  # before A's first attack
    assert np.isnan(t[5:10]).all()                # attack seconds
    assert t[10] == 0 and t[29] == 19             # A recovery
    assert np.isinf(t[30:50]).all()               # B does not inherit A's attack
    assert t[55] == 0 and t[59] == 4


def test_breakdown_bins_and_shares():
    y, g = _two_clients()
    al = np.zeros(60, dtype=bool)
    al[[0, 10, 12, 25, 30, 56]] = True
    al[7] = True                                  # alarm in attack: not a false alarm
    rows = {r["bin"]: r for r in false_alarm_breakdown(al, y, g, bins=(0, 5, 10, np.inf))}
    assert rows["[0, 5)"]["false_alarm_s"] == 3   # 10, 12, 56
    assert rows["[0, 5)"]["normal_s"] == 10       # 10-14 and 55-59
    assert rows["[5, 10)"]["false_alarm_s"] == 0
    assert rows["[10, inf)"]["false_alarm_s"] == 1          # 25
    assert rows["before first attack"]["false_alarm_s"] == 2  # 0 and 30 (B start)
    assert rows["before first attack"]["normal_s"] == 5 + 20
    assert rows["clean"]["false_alarm_s"] == 3
    shares = [r["fa_share"] for k, r in rows.items() if k != "clean"]
    assert sum(shares) == pytest.approx(1.0)
    assert rows["[0, 5)"]["fa_rate"] == pytest.approx(0.3)


def test_breakdown_valid_mask_drops_seconds():
    y, g = _two_clients()
    al = np.zeros(60, dtype=bool)
    al[0] = True
    valid = np.ones(60, dtype=bool)
    valid[:3] = False
    rows = {r["bin"]: r for r in false_alarm_breakdown(al, y, g, valid=valid)}
    assert rows["before first attack"]["false_alarm_s"] == 0
    assert rows["before first attack"]["normal_s"] == 2 + 20


def test_events_merge_below_gap_only():
    g = np.array(["A"] * 100)
    al = np.zeros(100, dtype=bool)
    al[[10, 19]] = True                           # 9 apart
    assert alarm_events(al, g, gap=10) == [(10, 20)]
    assert alarm_events(al, g, gap=9) == [(10, 11), (19, 20)]


def test_events_never_cross_clients():
    g = np.array(["A"] * 5 + ["B"] * 5)
    al = np.zeros(10, dtype=bool)
    al[[4, 5]] = True
    assert alarm_events(al, g, gap=60) == [(4, 5), (5, 6)]


def test_classify_events_three_cases():
    y, g = _two_clients()
    events = [(8, 12), (12, 14), (26, 28), (2, 4), (31, 33)]
    assert classify_events(events, y, g, recovery=10) == \
        ["attack", "recovery", "false", "false", "false"]


def test_attack_gaps():
    y = np.zeros(100, dtype=int)
    y[10:20] = 1
    y[50:55] = 1
    g = np.array(["A"] * 100)
    gaps = attack_gaps(y, g)
    assert [(a["start"], a["end"], a["length_s"]) for a in gaps] == [(10, 20, 10), (50, 55, 5)]
    assert np.isinf(gaps[0]["gap_s"]) and gaps[1]["gap_s"] == 30


def test_alarm_statistics_for_result_tables():
    from src.eval.recovery import alarms, detection_delays, false_events_per_day
    s = np.array([0.5, np.nan, 2.0, 0.1, 3.0, 3.0, 0.1, 0.1, 5.0, 0.1])
    a = alarms(s)
    assert a.tolist() == [False, False, True, False, True, True, False, False, True, False]
    y = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 0])
    assert detection_delays(a, y).tolist() == [1.0]          # attack starts at 3, first alarm at 4
    assert np.isnan(detection_delays(np.zeros(10, bool), y)[0])
    g = np.array(["C1"] * 10)
    valid = ~np.isnan(s)
    # events (gap 1): [2], [4,5] (attack), [8] -> with recovery 2: [2] is false, [8] too
    rate = false_events_per_day(a, y, g, valid, gap=1, recovery=2)
    normal_days = ((y == 0) & valid).sum() / 86_400
    assert rate == pytest.approx(2 / normal_days)
