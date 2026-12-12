"""Tests for the headroom numbers and the selection rule (src/agents/headroom.py, Report §4.1)."""

import pytest

from src.agents.headroom import SETTINGS, headroom, qualifies, select

SEEDS = [1, 2, 3, 4]


def row(setting, R, n_agents, heur, a, b):
    return dict(setting=setting, R=R, n_agents=n_agents, heuristic=heur, scripted_a=a, scripted_b=b,
                H=b - a, relative=(b - a) / a)


def test_settings_are_the_fixed_list():
    assert SETTINGS == {"S0": (2, 1, (2,)), "S1": (2, 2, (2, 3)), "S2": (3, 2, (2, 3))}


def test_headroom_numbers_and_paired_ci():
    h = headroom(SEEDS, {s: 14 for s in SEEDS}, {1: 10, 2: 10, 3: 12, 4: 12}, {1: 12, 2: 13, 3: 13, 4: 14})
    assert h["scripted_a"] == 11 and h["scripted_b"] == 13 and h["H"] == 2
    assert h["relative"] == pytest.approx(2 / 11) and h["heuristic_minus_a"] == 3
    lo, hi = h["H_ci"]
    assert lo < 2 < hi


def test_headroom_requires_same_seeds():
    with pytest.raises(ValueError):
        headroom(SEEDS, {s: 1 for s in SEEDS}, {s: 1 for s in SEEDS[:3]}, {s: 1 for s in SEEDS})


def test_thresholds_are_inclusive():
    assert qualifies(row("S1", 2, 4, 10.0, 10.0, 11.7))  # exactly 0.17 and exactly 10
    assert not qualifies(row("S1", 2, 4, 10.0, 10.0, 11.69))
    assert not qualifies(row("S1", 2, 4, 9.95, 10.0, 12.0))  # heuristic below 10


def test_choice_fewest_agents_then_smaller_r_and_s0_never_chosen():
    rows = [row("S0", 2, 3, 14, 10, 13),  # would pass, but it is the control
            row("S2", 2, 5, 20, 10, 13), row("S1", 3, 4, 20, 10, 13), row("S1", 2, 4, 20, 10, 13)]
    out = select(rows)
    assert out["switch"] and out["choice"] == ("S1", 2) and out["outcome"] == "switch"
    assert ("S0", 2) not in out["qualifying"]


def test_s1_at_r3_only_is_chosen():
    out = select([row("S1", 2, 4, 20, 15, 16), row("S1", 3, 4, 20, 10, 13), row("S2", 2, 5, 20, 10, 13)])
    assert out["choice"] == ("S1", 3) and out["outcome"] == "switch"


def test_s2_only_qualifies_means_discuss():
    out = select([row("S1", 2, 4, 20, 15, 16), row("S1", 3, 4, 20, 15, 16), row("S2", 2, 5, 20, 10, 13)])
    assert out == dict(qualifying=[("S2", 2)], choice=None, switch=False, outcome="discuss")


def test_nothing_qualifies_means_discuss_not_no_switch():
    out = select([row("S0", 2, 3, 13.5, 12.4, 13.5), row("S1", 2, 4, 20, 15, 16), row("S2", 3, 5, 20, 15, 16)])
    assert out == dict(qualifying=[], choice=None, switch=False, outcome="discuss")
