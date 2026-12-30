"""Command-line interface: ``absorption simulate`` and ``absorption fit``."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import __version__
from .bass import bass_cumulative, fit_bass
from .config import ConfigError, load_config
from .simulate import SimulationResult
from .summary import compare_scenarios, percentile_paths, summarise

__all__ = ["build_parser", "main"]


def _fmt_years(v: float | None) -> str:
    return "not reached" if v is None else f"{v:.2f}"


def _fmt_band(b: dict[str, float] | None, fmt: str = ",.0f") -> str:
    if b is None:
        return "beyond horizon"
    return f"{b['p10']:{fmt}} / {b['p50']:{fmt}} / {b['p90']:{fmt}}"


def format_summary(name: str, s: dict[str, Any]) -> str:
    """Text block for one scenario summary."""
    ttt = s["time_to_target_years"]
    tgt = 100 * s["occupancy_target"]
    thr = 100 * s["underutilisation_threshold"]
    lines = [
        f"[{name}]",
        f"  Years to {tgt:.0f}% of total area occupied (P10/P50/P90): "
        f"{_fmt_years(ttt['p10'])} / {_fmt_years(ttt['p50'])} / {_fmt_years(ttt['p90'])}"
        f"   (reached in {100 * ttt['share_reached']:.1f}% of runs)",
        f"  Years with released land below {thr:.0f}% occupied (P10/P50/P90): "
        f"{_fmt_band(s['underutilised_years'], '.2f')}",
    ]
    for year, band in s["jobs_at_year"].items():
        lines.append(f"  Direct jobs at year {year} (P10/P50/P90): {_fmt_band(band)}")
    lines += [
        f"  Final occupancy of released land, % (P10/P50/P90): "
        f"{_fmt_band({k: 100 * v for k, v in s['final_occupancy_of_released'].items()}, '.1f')}",
        f"  Final tenants (P10/P50/P90): {_fmt_band(s['final_tenants'])}",
        f"  Cumulative lease revenue (P10/P50/P90): {_fmt_band(s['cumulative_revenue'])}",
        f"  Mean enquiries / turned away for lack of land: "
        f"{s['mean_arrivals']:.1f} / {s['mean_turned_away']:.1f}",
    ]
    return "\n".join(lines)


def format_paths(result: SimulationResult) -> str:
    """Year-end table of median paths for the base case."""
    ppy = result.config.periods_per_year
    occ = np.percentile(100 * result.occupancy, [10, 50, 90], axis=0)
    absorbed = np.percentile(result.absorbed_ha, 50, axis=0)
    tenants = np.percentile(result.tenants, 50, axis=0)
    jobs = np.percentile(result.jobs, 50, axis=0)
    revenue = result.revenue.reshape(result.replications, -1)
    header = (
        f"{'Year':>4} {'Released':>9} {'Absorbed':>9} {'Occ% P10':>9} {'Occ% P50':>9} "
        f"{'Occ% P90':>9} {'Tenants':>8} {'Jobs':>9} {'Revenue/yr':>12}"
    )
    lines = [header, "-" * len(header)]
    for idx in range(ppy - 1, result.n_periods, ppy):
        year_rev = np.percentile(revenue[:, idx - ppy + 1 : idx + 1].sum(axis=1), 50)
        lines.append(
            f"{result.times[idx]:>4.0f} {result.released_ha[idx]:>9.1f} {absorbed[idx]:>9.1f} "
            f"{occ[0, idx]:>9.1f} {occ[1, idx]:>9.1f} {occ[2, idx]:>9.1f} "
            f"{tenants[idx]:>8.0f} {jobs[idx]:>9,.0f} {year_rev:>12,.0f}"
        )
    return "\n".join(lines)


def format_comparison(summaries: Sequence[tuple[str, dict[str, Any]]]) -> str:
    """Side-by-side comparison of scenario medians."""
    job_years = list(summaries[0][1]["jobs_at_year"].keys())
    width = max(len(n) for n, _ in summaries)
    header = f"{'Scenario':<{width}}  {'T-target P50':>12}  {'Underused yrs P50':>17}"
    for y in job_years:
        header += f"  {'Jobs yr ' + y + ' P50':>15}"
    header += f"  {'Revenue P50':>14}"
    lines = [header, "-" * len(header)]
    for name, s in summaries:
        row = (
            f"{name:<{width}}  {_fmt_years(s['time_to_target_years']['p50']):>12}  "
            f"{s['underutilised_years']['p50']:>17.2f}"
        )
        for y in job_years:
            band = s["jobs_at_year"][y]
            row += f"  {('n/a' if band is None else format(band['p50'], ',.0f')):>15}"
        row += f"  {s['cumulative_revenue']['p50']:>14,.0f}"
        lines.append(row)
    return "\n".join(lines)


def _write_paths_csv(path: Path, results: Sequence[tuple[str, SimulationResult]]) -> None:
    rows: list[dict[str, Any]] = []
    for name, res in results:
        for row in percentile_paths(res):
            rows.append({"scenario": name, **row})
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _cmd_simulate(args: argparse.Namespace) -> int:
    base, scenarios = load_config(args.config)
    if args.replications < 1:
        raise ConfigError("--replications must be at least 1")
    results = compare_scenarios(base, scenarios, args.replications, args.seed)
    summaries = [(name, summarise(res)) for name, res in results]
    base_res = results[0][1]

    d = base.demand
    demand_txt = (
        f"Bass diffusion (p={d.p:g}, q={d.q:g}, m={d.m:g} tenants)"
        if d.model == "bass"
        else f"Poisson arrivals ({d.rate_per_year:g} per year at full readiness)"
    )
    print(f"Zone: {base.name}")
    print(
        f"Total leasable area: {base.total_area_ha:,.1f} ha in {len(base.phases)} phase(s); "
        f"horizon {base.horizon_years:g} years; {base.periods_per_year} periods/year"
    )
    print(f"Demand model: {demand_txt}")
    print(f"Replications: {args.replications}; seed: {args.seed}")
    print()
    print("Base case - year-end medians (occupancy = share of released land)")
    print(format_paths(base_res))
    print()
    for name, s in summaries:
        print(format_summary(name, s))
        print()
    if len(summaries) > 1:
        print("Scenario comparison (same seed for every scenario)")
        print(format_comparison(summaries))
        print()

    if args.json:
        payload = {
            "tool": "absorption",
            "version": __version__,
            "scenarios": [{"name": name, "summary": s} for name, s in summaries],
        }
        Path(args.json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote summary JSON to {args.json}")
    if args.csv:
        _write_paths_csv(Path(args.csv), results)
        print(f"Wrote per-period percentile paths to {args.csv}")
    return 0


def read_takeup_csv(
    path: str | Path, time_col: str = "t", value_col: str = "cumulative"
) -> tuple[np.ndarray, np.ndarray]:
    """Read observed cumulative take-up from a CSV file.

    Lines starting with ``#`` are ignored. The file needs a header row with
    at least the time and value columns.
    """
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        raise ConfigError(f"take-up file not found: {p}") from None
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    reader = csv.DictReader(lines)
    fields = [f.strip() for f in (reader.fieldnames or [])]
    for col in (time_col, value_col):
        if col not in fields:
            raise ConfigError(f"{p}: column '{col}' not found; columns present: {fields}")
    t: list[float] = []
    y: list[float] = []
    for n, row in enumerate(reader, start=2):
        row = {(k or "").strip(): (v or "").strip() for k, v in row.items()}
        try:
            t.append(float(row[time_col]))
            y.append(float(row[value_col]))
        except ValueError:
            raise ConfigError(
                f"{p}: data row {n - 1}: could not read numbers from "
                f"{time_col}={row[time_col]!r}, {value_col}={row[value_col]!r}"
            ) from None
    return np.array(t), np.array(y)


def _cmd_fit(args: argparse.Namespace) -> int:
    t, y = read_takeup_csv(args.takeup, args.time_col, args.value_col)
    fit = fit_bass(t, y)
    fitted = bass_cumulative(t, fit.p, fit.q, fit.m)
    print(f"Bass fit to {fit.n_obs} observations from {args.takeup}")
    print(f"  p (innovation)       = {fit.p:.5f}")
    print(f"  q (imitation)        = {fit.q:.5f}")
    print(f"  m (market potential) = {fit.m:.2f}")
    print(f"  peak take-up time    = {fit.peak_time:.2f}")
    print(f"  SSE = {fit.sse:.4f}; R^2 = {fit.r_squared:.4f}")
    print()
    print(f"{'t':>6} {'observed':>10} {'fitted':>10} {'residual':>10}")
    for ti, yi, fi in zip(t, y, fitted):
        print(f"{ti:>6g} {yi:>10.2f} {fi:>10.2f} {yi - fi:>10.2f}")
    if args.json:
        payload = {
            "tool": "absorption",
            "version": __version__,
            "fit": fit.to_dict(),
            "t": t.tolist(),
            "observed": y.tolist(),
            "fitted": fitted.tolist(),
        }
        Path(args.json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nWrote fit JSON to {args.json}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(
        prog="absorption",
        description="Tenant absorption, occupancy and employment simulation for "
        "industrial parks and economic zones.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sim = sub.add_parser("simulate", help="run a stochastic absorption simulation")
    sim.add_argument("config", help="zone configuration JSON file")
    sim.add_argument("--replications", type=int, default=1000, help="number of runs (default 1000)")
    sim.add_argument("--seed", type=int, default=None, help="random seed for reproducibility")
    sim.add_argument("--json", metavar="FILE", help="write scenario summaries to a JSON file")
    sim.add_argument("--csv", metavar="FILE", help="write per-period percentile paths to a CSV file")
    sim.set_defaults(func=_cmd_simulate)

    fit = sub.add_parser("fit", help="fit Bass parameters to observed cumulative take-up")
    fit.add_argument("takeup", help="CSV file with time and cumulative take-up columns")
    fit.add_argument("--time-col", default="t", help="time column name (default: t)")
    fit.add_argument(
        "--value-col", default="cumulative", help="cumulative take-up column (default: cumulative)"
    )
    fit.add_argument("--json", metavar="FILE", help="write the fit to a JSON file")
    fit.set_defaults(func=_cmd_fit)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns a process exit code."""
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (ConfigError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
