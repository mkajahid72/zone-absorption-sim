"""Summary statistics, percentile paths and scenario comparison."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from .config import ZoneConfig
from .simulate import SimulationResult, simulate

__all__ = [
    "compare_scenarios",
    "percentile_paths",
    "summarise",
    "time_to_occupancy",
    "underutilised_years",
]

_PCTS = (10, 50, 90)


def _band(x: np.ndarray) -> dict[str, float]:
    """P10 / P50 / P90 (linear interpolation) plus the mean."""
    p10, p50, p90 = np.percentile(x, _PCTS)
    return {"p10": float(p10), "p50": float(p50), "p90": float(p90), "mean": float(np.mean(x))}


def time_to_occupancy(result: SimulationResult, target: float | None = None) -> np.ndarray:
    """Years until occupied land first reaches ``target`` x total planned area.

    Returns one value per replication; ``inf`` where the target is not reached
    within the horizon.
    """
    tgt = result.config.occupancy_target if target is None else float(target)
    hit = result.occupancy_of_total >= tgt - 1e-12
    first = hit.argmax(axis=1)
    return np.where(hit.any(axis=1), result.times[first], np.inf)


def underutilised_years(result: SimulationResult, threshold: float | None = None) -> np.ndarray:
    """Years in which released land is occupied below ``threshold`` (per replication).

    Only periods with land on the market count, so the measure captures how
    long serviced land sits substantially idle.
    """
    thr = (
        result.config.underutilisation_threshold if threshold is None else float(threshold)
    )
    on_market = result.released_ha[None, :] > 0
    below = (result.occupancy < thr) & on_market
    return below.sum(axis=1) * result.dt


def _period_index(result: SimulationResult, year: float) -> int | None:
    idx = int(round(year * result.config.periods_per_year)) - 1
    if idx < 0 or idx >= result.n_periods:
        return None
    return idx


def summarise(result: SimulationResult) -> dict[str, Any]:
    """Headline statistics across replications.

    Percentiles of time-to-target are taken over all replications with
    "not reached" treated as later than any finite time, using order
    statistics (no interpolation); a percentile that falls on a replication
    which never reaches the target is reported as ``None``.
    """
    cfg = result.config
    ttt = time_to_occupancy(result)
    q = np.quantile(ttt, [0.1, 0.5, 0.9], method="inverted_cdf")
    reached = np.isfinite(ttt)

    def _finite(v: float) -> float | None:
        return float(v) if math.isfinite(v) else None

    jobs_at: dict[str, dict[str, float] | None] = {}
    for year in cfg.job_years:
        idx = _period_index(result, year)
        jobs_at[f"{year:g}"] = None if idx is None else _band(result.jobs[:, idx])

    return {
        "zone": cfg.name,
        "replications": result.replications,
        "seed": result.seed,
        "horizon_years": cfg.horizon_years,
        "periods_per_year": cfg.periods_per_year,
        "total_area_ha": cfg.total_area_ha,
        "demand_model": cfg.demand.model,
        "occupancy_target": cfg.occupancy_target,
        "underutilisation_threshold": cfg.underutilisation_threshold,
        "time_to_target_years": {
            "p10": _finite(q[0]),
            "p50": _finite(q[1]),
            "p90": _finite(q[2]),
            "share_reached": float(reached.mean()),
        },
        "underutilised_years": _band(underutilised_years(result)),
        "jobs_at_year": jobs_at,
        "final_occupancy_of_released": _band(result.occupancy[:, -1]),
        "final_occupancy_of_total": _band(result.occupancy_of_total[:, -1]),
        "final_tenants": _band(result.tenants[:, -1]),
        "final_jobs": _band(result.jobs[:, -1]),
        "cumulative_revenue": _band(result.revenue.sum(axis=1)),
        "mean_arrivals": float(result.arrivals[:, -1].mean()),
        "mean_turned_away": float(result.turned_away[:, -1].mean()),
    }


def percentile_paths(result: SimulationResult) -> list[dict[str, float]]:
    """Per-period P10/P50/P90 of the main outputs, one dict per period."""
    series = {
        "absorbed_ha": result.absorbed_ha,
        "occupancy_pct": 100.0 * result.occupancy,
        "tenants": result.tenants,
        "jobs": result.jobs,
        "revenue": result.revenue,
    }
    bands = {name: np.percentile(arr, _PCTS, axis=0) for name, arr in series.items()}
    rows: list[dict[str, float]] = []
    for t in range(result.n_periods):
        row: dict[str, float] = {
            "period": t + 1,
            "year": float(result.times[t]),
            "released_ha": float(result.released_ha[t]),
        }
        for name, b in bands.items():
            for i, pct in enumerate(_PCTS):
                row[f"{name}_p{pct}"] = float(b[i, t])
        rows.append(row)
    return rows


def compare_scenarios(
    base: ZoneConfig,
    scenarios: Sequence[tuple[str, ZoneConfig]],
    replications: int = 1000,
    seed: int | None = None,
) -> list[tuple[str, SimulationResult]]:
    """Simulate the base case and each scenario with the same seed.

    Using a common seed means scenarios are compared on the same stream of
    random numbers, which reduces noise in the differences between them.
    Returns ``[("Base", result), (scenario_name, result), ...]``.
    """
    out = [("Base", simulate(base, replications, seed))]
    for name, cfg in scenarios:
        out.append((name, simulate(cfg, replications, seed)))
    return out
