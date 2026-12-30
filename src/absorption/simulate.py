"""Stochastic tenant absorption simulation.

All replications are advanced together, one period at a time, using arrays of
shape ``(replications, tenant_slots)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bass import bass_cdf
from .config import ZoneConfig

__all__ = ["SimulationResult", "expected_arrivals", "simulate"]


@dataclass(frozen=True)
class SimulationResult:
    """Per-period simulation paths.

    One-dimensional arrays have length ``n_periods``; two-dimensional arrays
    have shape ``(replications, n_periods)``. All values are measured at the
    end of each period except ``revenue``, which is the lease revenue earned
    during the period, and ``released_ha``, which is the land on the market
    during the period.
    """

    config: ZoneConfig
    seed: int | None
    times: np.ndarray
    released_ha: np.ndarray
    absorbed_ha: np.ndarray
    tenants: np.ndarray
    jobs: np.ndarray
    revenue: np.ndarray
    arrivals: np.ndarray
    turned_away: np.ndarray

    @property
    def replications(self) -> int:
        """Number of replications."""
        return int(self.absorbed_ha.shape[0])

    @property
    def n_periods(self) -> int:
        """Number of simulated periods."""
        return int(self.times.size)

    @property
    def dt(self) -> float:
        """Length of a period in years."""
        return 1.0 / self.config.periods_per_year

    @property
    def occupancy(self) -> np.ndarray:
        """Occupied land as a share of land released so far (0 where none released)."""
        rel = self.released_ha[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            occ = np.where(rel > 0, self.absorbed_ha / rel, 0.0)
        return np.minimum(occ, 1.0)

    @property
    def occupancy_of_total(self) -> np.ndarray:
        """Occupied land as a share of the total planned leasable area."""
        return np.minimum(self.absorbed_ha / self.config.total_area_ha, 1.0)


def expected_arrivals(config: ZoneConfig) -> np.ndarray:
    """Expected number of tenant arrivals in each period.

    * ``poisson``: ``rate_per_year * g_t * dt`` where ``g_t`` is the demand
      multiplier (infrastructure readiness times price factor).
    * ``bass``: ``m * (F(tau_t + g_t * dt) - F(tau_t))`` where the *effective
      diffusion time* ``tau_t`` is the running sum of ``g_s * dt``. With
      ``g = 1`` throughout this is exactly the closed-form Bass curve; with
      ``g < 1`` (e.g. before utilities are connected) diffusion is slowed and
      the deferred demand arrives later rather than being lost. ``m`` is
      rounded to a whole number of prospective tenants.
    """
    ppy = config.periods_per_year
    dt = 1.0 / ppy
    n = int(round(config.horizon_years * ppy))
    starts = np.arange(n) * dt
    g = config.demand_multiplier(starts)
    d = config.demand
    if d.model == "poisson":
        return d.rate_per_year * g * dt
    f_start, f_end = _bass_clock(config, g, dt)
    return round(d.m) * (f_end - f_start)


def _bass_clock(config: ZoneConfig, g: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Bass F at the start and end of each period on the effective time clock."""
    d = config.demand
    tau_end = np.cumsum(g * dt)
    tau_start = tau_end - g * dt
    return bass_cdf(tau_start, d.p, d.q), bass_cdf(tau_end, d.p, d.q)


def _grow(arr: np.ndarray, new_k: int, fill: float | int | bool) -> np.ndarray:
    out = np.full((arr.shape[0], new_k), fill, dtype=arr.dtype)
    out[:, : arr.shape[1]] = arr
    return out


def simulate(
    config: ZoneConfig, replications: int = 1000, seed: int | None = None
) -> SimulationResult:
    """Run ``replications`` independent stochastic simulations of the zone.

    Within each period the order of events is:

    1. existing tenants may exit (random churn with the sector's annual exit
       hazard; non-renewal at lease expiry), freeing their land;
    2. new tenants arrive, each draws a sector and a lognormal plot size, and
       takes a plot if enough released land is vacant - otherwise the enquiry
       is turned away. In ``poisson`` mode the count is Poisson with the
       expected arrivals as mean. In ``bass`` mode each of the prospective
       tenants that has not yet arrived does so with probability
       ``(F_end - F_start) / (1 - F_start)`` (a binomial draw), so cumulative
       arrivals never exceed ``m`` and their mean follows ``m F`` exactly;
    3. occupied land, tenants, jobs and lease revenue are recorded.

    Parameters
    ----------
    config:
        Validated zone configuration.
    replications:
        Number of independent replications (>= 1).
    seed:
        Seed for ``numpy.random.default_rng``; the same seed, configuration
        and replication count reproduce identical results.
    """
    if isinstance(replications, bool) or int(replications) != replications or replications < 1:
        raise ValueError(f"replications must be a positive integer, got {replications!r}")
    n_rep = int(replications)
    rng = np.random.default_rng(seed)

    ppy = config.periods_per_year
    dt = 1.0 / ppy
    n_per = int(round(config.horizon_years * ppy))
    starts = np.arange(n_per) * dt
    times = starts + dt
    released = config.released_area(starts)
    expected = expected_arrivals(config)
    is_bass = config.demand.model == "bass"
    m_int = int(round(config.demand.m)) if is_bass else 0
    if is_bass:
        f_start, f_end = _bass_clock(config, config.demand_multiplier(starts), dt)
        with np.errstate(divide="ignore", invalid="ignore"):
            hazard = np.where(f_start < 1.0, (f_end - f_start) / (1.0 - f_start), 0.0)
        hazard = np.clip(hazard, 0.0, 1.0)

    sec = config.sectors
    n_sec = len(sec)
    shares = np.array([s.share for s in sec])
    shares = shares / shares.sum()
    sigma = np.array([s.size_sigma for s in sec])
    mu = np.log(np.array([s.mean_size_ha for s in sec])) - 0.5 * sigma**2
    jobs_per_ha = np.array([s.jobs_per_ha for s in sec])
    rent = np.array([s.rent_per_ha_year for s in sec])
    ramp = np.array([s.ramp_years for s in sec])
    p_exit = 1.0 - np.exp(-np.array([s.exit_hazard for s in sec]) * dt)
    p_renew = np.array([s.renewal_probability for s in sec])
    term = np.array(
        [min(max(1, int(round(s.lease_term_years * ppy))), 2**40) for s in sec], dtype=np.int64
    )
    any_exit = bool(np.any(p_exit > 0))
    any_expiry = bool(np.any((term <= n_per) & (p_renew < 1.0)))

    k = 16
    size = np.zeros((n_rep, k))
    active = np.zeros((n_rep, k), dtype=bool)
    sector = np.zeros((n_rep, k), dtype=np.int64)
    start = np.zeros((n_rep, k), dtype=np.int64)
    lease_end = np.full((n_rep, k), -1, dtype=np.int64)
    count = np.zeros(n_rep, dtype=np.int64)
    cum_arrivals = np.zeros(n_rep, dtype=np.int64)
    cum_turned = np.zeros(n_rep, dtype=np.int64)

    out_abs = np.zeros((n_rep, n_per))
    out_ten = np.zeros((n_rep, n_per), dtype=np.int64)
    out_jobs = np.zeros((n_rep, n_per))
    out_rev = np.zeros((n_rep, n_per))
    out_arr = np.zeros((n_rep, n_per), dtype=np.int64)
    out_turn = np.zeros((n_rep, n_per), dtype=np.int64)

    for t in range(n_per):
        # 1. exits ---------------------------------------------------------
        if any_exit:
            churn = active & (rng.random((n_rep, k)) < p_exit[sector])
            active &= ~churn
        if any_expiry or np.any(term <= n_per):
            expiring = active & (lease_end == t)
            if expiring.any():
                renew = rng.random((n_rep, k)) < p_renew[sector]
                active &= ~(expiring & ~renew)
                renewed = expiring & renew
                lease_end[renewed] += term[sector[renewed]]

        # 2. arrivals ------------------------------------------------------
        if is_bass:
            n_new = rng.binomial(m_int - cum_arrivals, hazard[t])
        else:
            n_new = rng.poisson(expected[t], size=n_rep)
        cum_arrivals += n_new
        occupied = (size * active).sum(axis=1)
        for j in range(int(n_new.max()) if n_rep else 0):
            arriving = n_new > j
            s_idx = rng.choice(n_sec, size=n_rep, p=shares)
            plot = np.exp(mu[s_idx] + sigma[s_idx] * rng.standard_normal(n_rep))
            plot = np.clip(plot, config.min_plot_ha, config.max_plot_ha)
            fits = plot <= (released[t] - occupied)
            accept = arriving & fits
            cum_turned += arriving & ~fits
            rows = np.nonzero(accept)[0]
            if rows.size == 0:
                continue
            cols = count[rows]
            if int(cols.max()) >= k:
                new_k = 2 * k
                size = _grow(size, new_k, 0.0)
                active = _grow(active, new_k, False)
                sector = _grow(sector, new_k, 0)
                start = _grow(start, new_k, 0)
                lease_end = _grow(lease_end, new_k, -1)
                k = new_k
            size[rows, cols] = plot[rows]
            active[rows, cols] = True
            sector[rows, cols] = s_idx[rows]
            start[rows, cols] = t
            lease_end[rows, cols] = t + term[s_idx[rows]]
            count[rows] += 1
            occupied[rows] += plot[rows]

        # 3. record --------------------------------------------------------
        live = size * active
        age_years = (t - start + 1) * dt
        ramp_k = ramp[sector]
        with np.errstate(divide="ignore", invalid="ignore"):
            frac = np.where(ramp_k > 0, np.clip(age_years / ramp_k, 0.0, 1.0), 1.0)
        out_abs[:, t] = live.sum(axis=1)
        out_ten[:, t] = active.sum(axis=1)
        out_jobs[:, t] = (live * jobs_per_ha[sector] * frac).sum(axis=1)
        out_rev[:, t] = (live * rent[sector]).sum(axis=1) * config.price_index * dt
        out_arr[:, t] = cum_arrivals
        out_turn[:, t] = cum_turned

    # Guard against floating-point drift in the land constraint.
    out_abs = np.minimum(out_abs, released[None, :])

    return SimulationResult(
        config=config,
        seed=seed,
        times=times,
        released_ha=released,
        absorbed_ha=out_abs,
        tenants=out_ten,
        jobs=out_jobs,
        revenue=out_rev,
        arrivals=out_arr,
        turned_away=out_turn,
    )
