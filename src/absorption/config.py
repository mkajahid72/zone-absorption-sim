"""Zone configuration: data classes, validation and JSON loading."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

__all__ = [
    "ConfigError",
    "Demand",
    "Phase",
    "Sector",
    "ZoneConfig",
    "load_config",
    "parse_config",
    "parse_scenarios",
]


class ConfigError(ValueError):
    """Raised when a zone configuration is missing fields or has invalid values."""


@dataclass(frozen=True)
class Phase:
    """A tranche of leasable land released at ``year`` (years from zone start)."""

    year: float
    area_ha: float


@dataclass(frozen=True)
class Sector:
    """Tenant sector: share of arrivals, plot-size distribution and intensities."""

    name: str
    share: float
    mean_size_ha: float
    size_sigma: float
    jobs_per_ha: float
    ramp_years: float
    rent_per_ha_year: float
    lease_term_years: float
    renewal_probability: float
    exit_hazard: float


@dataclass(frozen=True)
class Demand:
    """Tenant arrival process.

    ``model`` is ``"bass"`` (uses ``p``, ``q``, ``m`` with ``m`` in tenants) or
    ``"poisson"`` (uses ``rate_per_year``, in tenant enquiries per year at full
    infrastructure readiness and reference price).
    """

    model: str
    p: float = 0.0
    q: float = 0.0
    m: float = 0.0
    rate_per_year: float = 0.0


@dataclass(frozen=True)
class ZoneConfig:
    """Complete, validated description of a zone to simulate."""

    name: str
    horizon_years: float
    periods_per_year: int
    phases: tuple[Phase, ...]
    sectors: tuple[Sector, ...]
    demand: Demand
    readiness: tuple[tuple[float, float], ...] = ((0.0, 1.0),)
    price_index: float = 1.0
    price_elasticity: float = 1.0
    min_plot_ha: float = 0.0
    max_plot_ha: float = math.inf
    occupancy_target: float = 0.8
    underutilisation_threshold: float = 0.5
    job_years: tuple[float, ...] = (5.0, 10.0)

    @property
    def total_area_ha(self) -> float:
        """Total leasable area over all phases."""
        return float(sum(ph.area_ha for ph in self.phases))

    @property
    def price_factor(self) -> float:
        """Demand multiplier from pricing, ``price_index ** (-elasticity)``."""
        return float(self.price_index ** (-self.price_elasticity))

    def released_area(self, t: np.ndarray | float) -> np.ndarray:
        """Cumulative leasable area released by time ``t`` (years)."""
        tt = np.asarray(t, dtype=float)
        out = np.zeros_like(tt)
        for ph in self.phases:
            out = out + np.where(tt + 1e-9 >= ph.year, ph.area_ha, 0.0)
        return out

    def readiness_level(self, t: np.ndarray | float) -> np.ndarray:
        """Infrastructure readiness in [0, 1] at time ``t`` (step function)."""
        tt = np.asarray(t, dtype=float)
        out = np.zeros_like(tt)
        for year, level in self.readiness:  # sorted by year
            out = np.where(tt + 1e-9 >= year, level, out)
        return out

    def demand_multiplier(self, t: np.ndarray | float) -> np.ndarray:
        """Combined readiness and price multiplier applied to tenant arrivals."""
        return self.readiness_level(t) * self.price_factor


# --------------------------------------------------------------------------- #
# Parsing helpers
# --------------------------------------------------------------------------- #


def _strip_notes(d: Mapping[str, Any]) -> dict[str, Any]:
    """Drop keys starting with ``_`` (free-text notes in the JSON)."""
    return {k: v for k, v in d.items() if not str(k).startswith("_")}


def _obj(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{where} must be a JSON object, got {type(value).__name__}")
    return _strip_notes(value)


def _check_keys(d: Mapping[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(set(d) - allowed)
    if unknown:
        raise ConfigError(
            f"{where}: unknown field(s) {unknown}; allowed fields are {sorted(allowed)}"
        )


def _num(
    d: Mapping[str, Any],
    key: str,
    where: str,
    *,
    default: float | None = None,
    lo: float | None = None,
    hi: float | None = None,
    lo_open: bool = False,
) -> float:
    if key not in d:
        if default is None:
            raise ConfigError(f"{where}: missing required field '{key}'")
        return float(default)
    v = d[key]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ConfigError(f"{where}: '{key}' must be a finite number, got {v!r}")
    v = float(v)
    if lo is not None and (v <= lo if lo_open else v < lo):
        op = ">" if lo_open else ">="
        raise ConfigError(f"{where}: '{key}' must be {op} {lo:g}, got {v:g}")
    if hi is not None and v > hi:
        raise ConfigError(f"{where}: '{key}' must be <= {hi:g}, got {v:g}")
    return v


def _parse_phases(raw: Any) -> tuple[Phase, ...]:
    if not isinstance(raw, list) or not raw:
        raise ConfigError("'phases' must be a non-empty list of {year, area_ha} objects")
    phases = []
    for i, item in enumerate(raw):
        where = f"phases[{i}]"
        d = _obj(item, where)
        _check_keys(d, {"year", "area_ha"}, where)
        phases.append(
            Phase(
                year=_num(d, "year", where, lo=0.0),
                area_ha=_num(d, "area_ha", where, lo=0.0, lo_open=True),
            )
        )
    return tuple(sorted(phases, key=lambda ph: ph.year))


_SECTOR_KEYS = {
    "name",
    "share",
    "mean_size_ha",
    "size_sigma",
    "jobs_per_ha",
    "ramp_years",
    "rent_per_ha_year",
    "lease_term_years",
    "renewal_probability",
    "exit_hazard",
}


def _parse_sectors(raw: Any) -> tuple[Sector, ...]:
    if not isinstance(raw, list) or not raw:
        raise ConfigError("'sectors' must be a non-empty list of sector objects")
    sectors = []
    for i, item in enumerate(raw):
        where = f"sectors[{i}]"
        d = _obj(item, where)
        _check_keys(d, _SECTOR_KEYS, where)
        name = d.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ConfigError(f"{where}: 'name' must be a non-empty string")
        where = f"sector '{name}'"
        sectors.append(
            Sector(
                name=name,
                share=_num(d, "share", where, lo=0.0, hi=1.0),
                mean_size_ha=_num(d, "mean_size_ha", where, lo=0.0, lo_open=True),
                size_sigma=_num(d, "size_sigma", where, default=0.0, lo=0.0),
                jobs_per_ha=_num(d, "jobs_per_ha", where, lo=0.0),
                ramp_years=_num(d, "ramp_years", where, default=0.0, lo=0.0),
                rent_per_ha_year=_num(d, "rent_per_ha_year", where, default=0.0, lo=0.0),
                lease_term_years=_num(
                    d, "lease_term_years", where, default=1e9, lo=0.0, lo_open=True
                ),
                renewal_probability=_num(
                    d, "renewal_probability", where, default=1.0, lo=0.0, hi=1.0
                ),
                exit_hazard=_num(d, "exit_hazard", where, default=0.0, lo=0.0),
            )
        )
    names = [s.name for s in sectors]
    if len(set(names)) != len(names):
        raise ConfigError(f"sector names must be unique, got {names}")
    total = sum(s.share for s in sectors)
    if abs(total - 1.0) > 1e-6:
        raise ConfigError(f"sector shares must sum to 1.0, got {total:.6f}")
    return tuple(sectors)


def _parse_demand(raw: Any) -> Demand:
    d = _obj(raw, "demand")
    model = d.get("model")
    if model == "bass":
        _check_keys(d, {"model", "p", "q", "m"}, "demand (bass)")
        return Demand(
            model="bass",
            p=_num(d, "p", "demand", lo=0.0, lo_open=True),
            q=_num(d, "q", "demand", lo=0.0),
            m=_num(d, "m", "demand", lo=1.0),
        )
    if model == "poisson":
        _check_keys(d, {"model", "rate_per_year"}, "demand (poisson)")
        return Demand(
            model="poisson",
            rate_per_year=_num(d, "rate_per_year", "demand", lo=0.0),
        )
    raise ConfigError(f"demand: 'model' must be \"bass\" or \"poisson\", got {model!r}")


def _parse_readiness(raw: Any) -> tuple[tuple[float, float], ...]:
    if not isinstance(raw, list) or not raw:
        raise ConfigError(
            "infrastructure: 'readiness' must be a non-empty list of {year, level} objects"
        )
    steps = []
    for i, item in enumerate(raw):
        where = f"infrastructure.readiness[{i}]"
        d = _obj(item, where)
        _check_keys(d, {"year", "level"}, where)
        steps.append(
            (_num(d, "year", where, lo=0.0), _num(d, "level", where, lo=0.0, hi=1.0))
        )
    return tuple(sorted(steps, key=lambda s: s[0]))


_TOP_KEYS = {
    "name",
    "horizon_years",
    "periods_per_year",
    "phases",
    "sectors",
    "demand",
    "infrastructure",
    "pricing",
    "plots",
    "metrics",
    "scenarios",
}


def parse_config(raw: Mapping[str, Any]) -> ZoneConfig:
    """Validate a configuration dictionary and build a :class:`ZoneConfig`.

    Keys beginning with an underscore (e.g. ``"_note"``) are ignored anywhere
    in the document. A ``"scenarios"`` key is accepted but not interpreted
    here; see :func:`parse_scenarios`.
    """
    d = _obj(raw, "configuration")
    _check_keys(d, _TOP_KEYS, "configuration")
    for key in ("phases", "sectors", "demand"):
        if key not in d:
            raise ConfigError(f"configuration: missing required field '{key}'")

    horizon = _num(d, "horizon_years", "configuration", lo=0.0, lo_open=True)
    ppy_f = _num(d, "periods_per_year", "configuration", default=4, lo=1.0, hi=365.0)
    if ppy_f != int(ppy_f):
        raise ConfigError(f"'periods_per_year' must be a whole number, got {ppy_f:g}")
    ppy = int(ppy_f)
    if round(horizon * ppy) < 1:
        raise ConfigError("'horizon_years' is shorter than one simulation period")

    infra = _obj(d.get("infrastructure", {}), "infrastructure")
    _check_keys(infra, {"readiness"}, "infrastructure")
    readiness = (
        _parse_readiness(infra["readiness"]) if "readiness" in infra else ((0.0, 1.0),)
    )

    pricing = _obj(d.get("pricing", {}), "pricing")
    _check_keys(pricing, {"price_index", "elasticity"}, "pricing")
    plots = _obj(d.get("plots", {}), "plots")
    _check_keys(plots, {"min_ha", "max_ha"}, "plots")
    metrics = _obj(d.get("metrics", {}), "metrics")
    _check_keys(
        metrics, {"occupancy_target", "underutilisation_threshold", "job_years"}, "metrics"
    )

    min_plot = _num(plots, "min_ha", "plots", default=0.0, lo=0.0)
    max_plot = (
        _num(plots, "max_ha", "plots", lo=0.0, lo_open=True) if "max_ha" in plots else math.inf
    )
    if max_plot < min_plot:
        raise ConfigError(f"plots: 'max_ha' ({max_plot:g}) is below 'min_ha' ({min_plot:g})")

    job_years_raw = metrics.get("job_years", [5, 10])
    if not isinstance(job_years_raw, list) or not all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 for v in job_years_raw
    ):
        raise ConfigError("metrics: 'job_years' must be a list of positive numbers")

    name = d.get("name", "Zone")
    if not isinstance(name, str):
        raise ConfigError("'name' must be a string")

    return ZoneConfig(
        name=name,
        horizon_years=horizon,
        periods_per_year=ppy,
        phases=_parse_phases(d["phases"]),
        sectors=_parse_sectors(d["sectors"]),
        demand=_parse_demand(d["demand"]),
        readiness=readiness,
        price_index=_num(pricing, "price_index", "pricing", default=1.0, lo=0.0, lo_open=True),
        price_elasticity=_num(pricing, "elasticity", "pricing", default=1.0, lo=0.0),
        min_plot_ha=min_plot,
        max_plot_ha=max_plot,
        occupancy_target=_num(
            metrics, "occupancy_target", "metrics", default=0.8, lo=0.0, hi=1.0, lo_open=True
        ),
        underutilisation_threshold=_num(
            metrics, "underutilisation_threshold", "metrics", default=0.5, lo=0.0, hi=1.0
        ),
        job_years=tuple(float(v) for v in job_years_raw),
    )


def _deep_merge(base: dict[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``overrides`` into a copy of ``base`` (lists are replaced)."""
    out = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def parse_scenarios(raw: Mapping[str, Any]) -> list[tuple[str, ZoneConfig]]:
    """Build the scenario variants declared under ``"scenarios"``.

    Each scenario is ``{"name": ..., "overrides": {...}}``; the overrides are
    deep-merged onto the base configuration (objects merge key by key, lists
    and scalars are replaced) and the result is validated like any other
    configuration.
    """
    base = {k: v for k, v in raw.items() if k != "scenarios"}
    items = raw.get("scenarios", [])
    if not isinstance(items, list):
        raise ConfigError("'scenarios' must be a list")
    out: list[tuple[str, ZoneConfig]] = []
    for i, item in enumerate(items):
        where = f"scenarios[{i}]"
        d = _obj(item, where)
        _check_keys(d, {"name", "overrides"}, where)
        name = d.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ConfigError(f"{where}: 'name' must be a non-empty string")
        overrides = d.get("overrides")
        if not isinstance(overrides, Mapping) or not overrides:
            raise ConfigError(f"{where}: 'overrides' must be a non-empty object")
        if "scenarios" in overrides:
            raise ConfigError(f"{where}: overrides cannot contain 'scenarios'")
        try:
            cfg = parse_config(_deep_merge(base, overrides))
        except ConfigError as exc:
            raise ConfigError(f"scenario '{name}': {exc}") from exc
        out.append((name, cfg))
    names = [n for n, _ in out]
    if len(set(names)) != len(names):
        raise ConfigError(f"scenario names must be unique, got {names}")
    return out


def load_config(path: str | Path) -> tuple[ZoneConfig, list[tuple[str, ZoneConfig]]]:
    """Load a zone JSON file.

    Returns the base configuration and the list of ``(name, config)`` scenario
    variants (empty if the file declares none).
    """
    p = Path(path)
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"configuration file not found: {p}") from None
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{p}: not valid JSON ({exc})") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{p}: top level must be a JSON object")
    return parse_config(raw), parse_scenarios(raw)
