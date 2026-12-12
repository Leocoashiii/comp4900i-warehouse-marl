"""Tests for the report figures (Report Figures 2-4): numbers come from the stored results and agree with the stored
summary tables; every figure writes its PDF, PNG and data CSV. Tests that need results/ are skipped without it."""

import importlib.util
import json
import os
import shutil

import numpy as np
import pytest

from src.viz import report_data as R

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "report", "data")
RESULTS = os.path.join(ROOT, "results")
needs_results = pytest.mark.skipif(not os.path.isdir(os.path.join(RESULTS, "e2_test", "runs")),
                                   reason="results/ not present")


def _script():
    spec = importlib.util.spec_from_file_location("plot_report_figures",
                                                  os.path.join(ROOT, "scripts", "plot_report_figures.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_validation_curves_and_points():
    curves = R.validation_curves(DATA)
    assert sorted(curves) == ["IPPO-A", "IPPO-B", "MAPPO-A", "MAPPO-B"]
    for steps, vals in curves.values():
        assert vals.shape == (5, len(steps)) and steps[0] == 0 and steps[-1] == 20_000_000
    pts = R.test_points(DATA)
    assert all(len(pts[s][p]) == 5 for s in pts for p in R.POINTS)
    assert np.mean(pts["IPPO-B"][20_000_000]) == pytest.approx(13.35, abs=0.01)
    assert np.mean(pts["IPPO-A"][10_000_000]) == pytest.approx(11.61, abs=0.01)


def test_budget_2m_registered_numbers():
    groups, diffs = R.budget_2m(DATA)
    assert [len(v) for v in groups.values()] == [5] * 5
    main = diffs[0]
    assert main["main"] and main["diff"] == pytest.approx(1.06, abs=1e-6)
    assert (main["lo"], main["hi"]) == pytest.approx((0.6006, 1.5194), abs=1e-4)
    assert sum(d["main"] for d in diffs) == 1
    refs = R.references(DATA)
    assert refs["heuristic"]["deliveries"] == pytest.approx(13.47)
    assert refs["scripted-A"]["deliveries"] == pytest.approx(12.43)


def test_disagreement_with_registered_table_stops(tmp_path):
    data = tmp_path / "data"
    shutil.copytree(DATA, data)
    p = data / "test" / "summary.json"
    s = json.loads(p.read_text())
    s["comparison_1_B_vs_A"]["A"]["0"] += 0.5  # a per-seed value that no longer matches the other summaries
    p.write_text(json.dumps(s))
    with pytest.raises(R.DataMismatch):
        R.budget_2m(str(data))
    q = data / "e2_test" / "summary.json"
    s2 = json.loads(q.read_text())
    s2["points_table"]["sample"]["IPPO-B"]["20000000"]["mean"] += 0.01
    q.write_text(json.dumps(s2))
    with pytest.raises(R.DataMismatch):
        R.test_points(str(data))


def test_rolling_median_and_onset():
    x = np.array([1, 100, 1, 1, 5, 5, 5], dtype=float)
    m = R.rolling_median(x, 3)
    assert m.tolist() == [50.5, 1, 1, 1, 5, 5, 5]  # ends use the shrunken window, no padding
    steps = np.arange(7) * 10
    assert R.onset(steps, m, 2.0) == 40  # stays above from step 40 to the end
    assert R.onset(steps, np.array([3, 3, 0, 0, 0, 0, 0.0]), 2.0) is None


def test_data_figures_write_files(tmp_path):
    mod = _script()
    mod.fig1(str(tmp_path), DATA)
    mod.fig2(str(tmp_path), DATA)
    mod.fig4(str(tmp_path), DATA)
    for name in ("fig1_validation_curves", "fig2_test_vs_training", "fig4_budget_2m"):
        for ext in ("pdf", "png"):
            assert (tmp_path / f"{name}.{ext}").stat().st_size > 0
        assert (tmp_path / "data" / f"{name}.csv").stat().st_size > 0


@needs_results
def test_results_figures(tmp_path):
    sec = R.secondary(RESULTS, DATA)  # cross-checked inside (2M and 20M tables)
    assert sec["IPPO-B"][20_000_000]["clashes"] and len(sec["IPPO-B"][20_000_000]["clashes"]) == 5
    assert np.mean(sec["IPPO-A"][2_000_000]["duplicate_fraction"]) == pytest.approx(0.2744, abs=1e-4)  # pooled
    hr = R.headroom(RESULTS)
    assert hr[("S0", 2)]["heuristic"][2] == 20
    vl = R.value_loss(RESULTS)
    assert len(vl["IPPO-A"]) == 5
    mod = _script()
    mod.fig3(str(tmp_path), RESULTS)
    mod.fig5(str(tmp_path), RESULTS)
    mod.fig6(str(tmp_path), RESULTS, DATA)
    for name in ("fig3_carrier_value_loss", "fig5_headroom", "fig6_secondary_metrics"):
        assert (tmp_path / f"{name}.png").stat().st_size > 0
        assert (tmp_path / "data" / f"{name}.csv").stat().st_size > 0
