"""Tests for the stochastic absorption simulation and its summaries."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from absorption import (
    ConfigError,
    bass_cdf,
    load_config,
    parse_config,
    parse_scenarios,
    simulate,
    summarise,
)
from absorption.cli import main
from absorption.summary import percentile_paths, time_to_occupancy, underutilised_years

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def base_raw() -> dict:
    """Small two-sector zone used across tests."""
    return {
        "name": "Test zone",
        "horizon_years": 12,
        "periods_per_year": 4,
        "phases": [{"year": 0, "area_ha": 40}, {"year": 4, "area_ha": 60}],
        "demand": {"model": "bass", "p": 0.03, "q": 0.4, "m": 60},
        "sectors": [
            {
                "name": "A",
                "share": 0.6,
                "mean_size_ha": 2.0,
                "size_sigma": 0.5,
                "jobs_per_ha": 100,
                "ramp_years": 2,
                "rent_per_ha_year": 1000,
                "lease_term_years": 5,
                "renewal_probability": 0.7,
                "exit_hazard": 0.03,
            },
            {
                "name": "B",
                "share": 0.4,
                "mean_size_ha": 3.0,
                "size_sigma": 0.4,
                "jobs_per_ha": 30,
                "ramp_years": 1,
                "rent_per_ha_year": 800,
                "lease_term_years": 8,
                "renewal_probability": 0.8,
                "exit_hazard": 0.02,
            },
        ],
    }


def deterministic_raw() -> dict:
    """One sector, fixed 2 ha plots, no churn, no ramp-up: hand-checkable."""
    return {
        "horizon_years": 6,
        "periods_per_year": 4,
        "phases": [{"year": 0, "area_ha": 1e6}],
        "demand": {"model": "poisson", "rate_per_year": 5},
        "sectors": [
            {
                "name": "Only",
                "share": 1.0,
                "mean_size_ha": 2.0,
                "size_sigma": 0.0,
                "jobs_per_ha": 50,
                "ramp_years": 0,
                "rent_per_ha_year": 1000,
            }
        ],
    }


def test_land_and_occupancy_constraints_hold():
    res = simulate(parse_config(base_raw()), replications=300, seed=1)
    assert res.absorbed_ha.shape == (300, 48)
    assert np.all(res.absorbed_ha >= 0)
    assert np.all(res.absorbed_ha <= res.released_ha[None, :] + 1e-9)
    assert np.all((res.occupancy >= 0) & (res.occupancy <= 1.0))
    assert np.all(res.occupancy_of_total <= 1.0)
    assert np.all(res.tenants >= 0) and np.all(res.jobs >= 0) and np.all(res.revenue >= 0)
    # Land is tight in this zone, so some enquiries must have been turned away.
    assert res.turned_away[:, -1].sum() > 0
    np.testing.assert_array_equal(res.released_ha[:16], 40.0)
    np.testing.assert_array_equal(res.released_ha[16:], 100.0)


def test_same_seed_reproduces_and_different_seed_differs():
    cfg = parse_config(base_raw())
    a = simulate(cfg, replications=100, seed=42)
    b = simulate(cfg, replications=100, seed=42)
    c = simulate(cfg, replications=100, seed=43)
    np.testing.assert_array_equal(a.absorbed_ha, b.absorbed_ha)
    np.testing.assert_array_equal(a.jobs, b.jobs)
    np.testing.assert_array_equal(a.revenue, b.revenue)
    assert summarise(a) == summarise(b)
    assert not np.array_equal(a.absorbed_ha, c.absorbed_ha)


def test_bass_arrivals_match_closed_form_in_expectation():
    raw = base_raw()
    raw["phases"] = [{"year": 0, "area_ha": 1e6}]  # land never binds
    raw["demand"] = {"model": "bass", "p": 0.03, "q": 0.4, "m": 200}
    cfg = parse_config(raw)
    res = simulate(cfg, replications=4000, seed=5)
    expected = 200 * bass_cdf(res.times, 0.03, 0.4)
    mean = res.arrivals.mean(axis=0)
    for year in (3, 6, 12):
        i = year * 4 - 1
        se = np.sqrt(expected[i] / 4000)
        assert abs(mean[i] - expected[i]) < 5 * se + 0.05
    assert res.arrivals.max() <= 200  # never more than the market potential
    assert res.turned_away.sum() == 0


def test_poisson_arrivals_match_rate_and_respect_readiness():
    raw = deterministic_raw()
    raw["infrastructure"] = {"readiness": [{"year": 0, "level": 0.0}, {"year": 2, "level": 1.0}]}
    res = simulate(parse_config(raw), replications=4000, seed=9)
    # Nothing can arrive while readiness is zero (first 2 years = 8 periods).
    assert res.arrivals[:, :8].sum() == 0
    assert res.tenants[:, :8].sum() == 0
    # Afterwards: 5 enquiries/year for 4 years -> mean 20, variance 20.
    final = res.arrivals[:, -1]
    assert abs(final.mean() - 20.0) < 5 * np.sqrt(20 / 4000)
    assert final.var() == pytest.approx(20.0, rel=0.15)


def test_jobs_and_revenue_identities_without_churn_or_ramp():
    res = simulate(parse_config(deterministic_raw()), replications=200, seed=3)
    np.testing.assert_allclose(res.absorbed_ha, 2.0 * res.tenants)
    np.testing.assert_array_equal(res.tenants, res.arrivals)
    np.testing.assert_allclose(res.jobs, 50 * res.absorbed_ha)
    np.testing.assert_allclose(res.revenue, 1000 * res.absorbed_ha * 0.25)
    assert np.all(np.diff(res.absorbed_ha, axis=1) >= 0)


def test_ramp_up_scales_jobs_linearly():
    raw = deterministic_raw()
    raw["horizon_years"] = 1
    raw["sectors"][0]["ramp_years"] = 100.0  # nobody finishes ramping
    res = simulate(parse_config(raw), replications=50, seed=2)
    assert np.all(res.jobs <= 50 * res.absorbed_ha * (1.0 / 100.0) + 1e-9)
    assert res.jobs.sum() > 0


def test_price_factor_scales_poisson_demand():
    raw = deterministic_raw()
    raw["pricing"] = {"price_index": 0.5, "elasticity": 1.0}  # factor = 2
    cfg = parse_config(raw)
    assert cfg.price_factor == pytest.approx(2.0)
    res = simulate(cfg, replications=4000, seed=11)
    assert abs(res.arrivals[:, -1].mean() - 60.0) < 5 * np.sqrt(60 / 4000)
    # Revenue is charged at the discounted price.
    np.testing.assert_allclose(res.revenue, 0.5 * 1000 * res.absorbed_ha * 0.25)


def test_delayed_readiness_slows_take_up_and_adds_underutilised_years():
    raw = base_raw()
    raw["scenarios"] = [
        {
            "name": "Delayed",
            "overrides": {
                "infrastructure": {
                    "readiness": [{"year": 0, "level": 0.1}, {"year": 4, "level": 1.0}]
                }
            },
        }
    ]
    base = parse_config(raw)
    (name, delayed), = parse_scenarios(raw)
    assert name == "Delayed"
    assert delayed.readiness == ((0.0, 0.1), (4.0, 1.0))
    assert delayed.sectors == base.sectors  # untouched parts are inherited
    sb = summarise(simulate(base, 500, seed=8))
    sd = summarise(simulate(delayed, 500, seed=8))
    assert sd["jobs_at_year"]["5"]["p50"] < sb["jobs_at_year"]["5"]["p50"]
    assert sd["underutilised_years"]["p50"] > sb["underutilised_years"]["p50"]


def test_time_to_target_and_underutilisation_definitions():
    cfg = parse_config(deterministic_raw())
    res = simulate(cfg, replications=20, seed=0)
    # 1e6 ha zone: the 80% target is never reached and land is always underused.
    assert np.all(np.isinf(time_to_occupancy(res)))
    np.testing.assert_allclose(underutilised_years(res), 6.0)
    s = summarise(res)
    assert s["time_to_target_years"] == {
        "p10": None,
        "p50": None,
        "p90": None,
        "share_reached": 0.0,
    }
    assert s["jobs_at_year"]["10"] is None  # beyond the 6-year horizon
    assert s["jobs_at_year"]["5"]["p50"] > 0
    # A target of zero is met in the very first period.
    np.testing.assert_allclose(time_to_occupancy(res, target=0.0), 0.25)
    rows = percentile_paths(res)
    assert len(rows) == 24 and rows[-1]["year"] == 6.0
    assert rows[-1]["absorbed_ha_p10"] <= rows[-1]["absorbed_ha_p50"] <= rows[-1]["absorbed_ha_p90"]


def test_config_validation_messages():
    raw = base_raw()
    bad = copy.deepcopy(raw)
    bad["sectors"][0]["share"] = 0.9
    with pytest.raises(ConfigError, match="shares must sum to 1"):
        parse_config(bad)
    bad = copy.deepcopy(raw)
    del bad["phases"]
    with pytest.raises(ConfigError, match="missing required field 'phases'"):
        parse_config(bad)
    bad = copy.deepcopy(raw)
    bad["demand"] = {"model": "gompertz"}
    with pytest.raises(ConfigError, match="bass.*poisson"):
        parse_config(bad)
    bad = copy.deepcopy(raw)
    bad["sectors"][1]["jobs_per_ha"] = -1
    with pytest.raises(ConfigError, match="sector 'B'.*jobs_per_ha"):
        parse_config(bad)
    bad = copy.deepcopy(raw)
    bad["horizon"] = 10
    with pytest.raises(ConfigError, match="unknown field"):
        parse_config(bad)
    with pytest.raises(ValueError, match="positive integer"):
        simulate(parse_config(raw), replications=0)


def test_example_config_loads_and_cli_runs(tmp_path, capsys):
    cfg, scenarios = load_config(EXAMPLES / "zone.json")
    assert cfg.total_area_ha == 200.0
    assert [n for n, _ in scenarios] == ["Delayed power connection", "Lower pricing (-15%)"]

    out_json = tmp_path / "out.json"
    out_csv = tmp_path / "paths.csv"
    code = main(
        [
            "simulate",
            str(EXAMPLES / "zone.json"),
            "--replications",
            "50",
            "--seed",
            "7",
            "--json",
            str(out_json),
            "--csv",
            str(out_csv),
        ]
    )
    assert code == 0
    text = capsys.readouterr().out
    assert "Scenario comparison" in text and "Delayed power connection" in text
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert [s["name"] for s in payload["scenarios"]][0] == "Base"
    assert len(out_csv.read_text(encoding="utf-8").splitlines()) == 1 + 3 * 60

    assert main(["fit", str(EXAMPLES / "takeup.csv")]) == 0
    assert "m (market potential)" in capsys.readouterr().out

    assert main(["simulate", str(tmp_path / "missing.json")]) == 2
    assert "not found" in capsys.readouterr().err
