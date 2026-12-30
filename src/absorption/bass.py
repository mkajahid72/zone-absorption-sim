"""Bass diffusion model: closed-form curves and least-squares calibration.

The Bass model describes cumulative adoption (here: cumulative tenant take-up)
as

    F(t) = (1 - exp(-(p + q) t)) / (1 + (q / p) exp(-(p + q) t))

where ``p`` is the coefficient of innovation (take-up that happens regardless
of who is already in the zone), ``q`` the coefficient of imitation (take-up
driven by the presence of existing tenants) and ``t`` the time since launch.
Cumulative take-up is ``N(t) = m F(t)`` with market potential ``m``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np

__all__ = ["BassFit", "bass_cdf", "bass_cumulative", "bass_peak_time", "fit_bass"]


def _check_pq(p: float, q: float) -> None:
    if not (math.isfinite(p) and p > 0):
        raise ValueError(f"Bass innovation coefficient p must be > 0, got {p!r}")
    if not (math.isfinite(q) and q >= 0):
        raise ValueError(f"Bass imitation coefficient q must be >= 0, got {q!r}")


def bass_cdf(t: float | Sequence[float] | np.ndarray, p: float, q: float) -> np.ndarray:
    """Cumulative adoption fraction F(t) of the Bass model.

    Parameters
    ----------
    t:
        Time since launch (scalar or array). Negative times are treated as 0.
    p, q:
        Innovation (``p > 0``) and imitation (``q >= 0``) coefficients, per
        unit of ``t``.

    Returns
    -------
    numpy.ndarray
        ``F(t)`` in ``[0, 1)``, same shape as ``t``.
    """
    _check_pq(p, q)
    tt = np.clip(np.asarray(t, dtype=float), 0.0, None)
    e = np.exp(-(p + q) * tt)
    return (1.0 - e) / (1.0 + (q / p) * e)


def bass_cumulative(
    t: float | Sequence[float] | np.ndarray, p: float, q: float, m: float
) -> np.ndarray:
    """Cumulative adoption ``N(t) = m F(t)`` for market potential ``m``."""
    if not (math.isfinite(m) and m >= 0):
        raise ValueError(f"Bass market potential m must be >= 0, got {m!r}")
    return m * bass_cdf(t, p, q)


def bass_peak_time(p: float, q: float) -> float:
    """Time of peak take-up rate, ``t* = ln(q / p) / (p + q)``.

    Returns 0.0 when ``q <= p`` (the take-up rate is then highest at launch).
    """
    _check_pq(p, q)
    if q <= p:
        return 0.0
    return math.log(q / p) / (p + q)


@dataclass(frozen=True)
class BassFit:
    """Result of :func:`fit_bass`."""

    p: float
    q: float
    m: float
    sse: float
    r_squared: float
    peak_time: float
    n_obs: int

    def to_dict(self) -> dict[str, float]:
        """Plain-dict form (JSON serialisable)."""
        return asdict(self)


def _profile_sse(
    p: np.ndarray, q: np.ndarray, t: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """SSE and optimal ``m`` on a (p, q) grid.

    For fixed ``(p, q)`` the model is linear in ``m``, so the least-squares
    ``m`` is ``sum(F y) / sum(F^2)`` in closed form.
    """
    pp = p[:, None, None]
    qq = q[None, :, None]
    e = np.exp(-(pp + qq) * t[None, None, :])
    f = (1.0 - e) / (1.0 + (qq / pp) * e)
    ff = np.einsum("ijk,ijk->ij", f, f)
    fy = np.einsum("ijk,k->ij", f, y)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.where(ff > 0, fy / ff, 0.0)
    resid = m[:, :, None] * f - y[None, None, :]
    sse = np.einsum("ijk,ijk->ij", resid, resid)
    return sse, m


def fit_bass(
    t: Sequence[float] | np.ndarray,
    cumulative: Sequence[float] | np.ndarray,
    *,
    p_bounds: tuple[float, float] = (1e-4, 0.5),
    q_bounds: tuple[float, float] = (1e-3, 2.0),
    grid_size: int = 48,
    refinements: int = 14,
) -> BassFit:
    """Least-squares fit of Bass parameters to observed cumulative take-up.

    Minimises ``sum_i (m F(t_i; p, q) - y_i)^2``. A log-spaced grid over
    ``(p, q)`` is searched, with ``m`` profiled out in closed form, and the
    grid is then repeatedly re-centred and narrowed around the best cell.

    Parameters
    ----------
    t:
        Observation times since launch (same unit the fitted ``p`` and ``q``
        will be expressed in, typically years). Must be non-negative.
    cumulative:
        Observed cumulative take-up at each time (tenants, hectares, ...).
    p_bounds, q_bounds:
        Search bounds for ``p`` and ``q``.
    grid_size:
        Number of grid points per parameter per round.
    refinements:
        Number of zoom-in rounds after the initial grid.

    Notes
    -----
    The market potential ``m`` is only well identified when the observations
    extend past the inflection of the curve; with early data only, many
    ``(q, m)`` pairs fit almost equally well.
    """
    tt = np.asarray(t, dtype=float).ravel()
    yy = np.asarray(cumulative, dtype=float).ravel()
    if tt.shape != yy.shape:
        raise ValueError(
            f"t and cumulative must have the same length, got {tt.size} and {yy.size}"
        )
    if tt.size < 4:
        raise ValueError("at least 4 observations are needed to fit p, q and m")
    if not (np.all(np.isfinite(tt)) and np.all(np.isfinite(yy))):
        raise ValueError("t and cumulative must be finite numbers")
    if np.any(tt < 0):
        raise ValueError("t must be non-negative (time since launch)")
    if np.any(yy < 0):
        raise ValueError("cumulative take-up must be non-negative")
    if not np.any(yy > 0) or not np.any(tt > 0):
        raise ValueError("need at least one positive observation at t > 0")
    for name, (lo, hi) in (("p_bounds", p_bounds), ("q_bounds", q_bounds)):
        if not (0 < lo < hi):
            raise ValueError(f"{name} must satisfy 0 < low < high, got {(lo, hi)!r}")
    if grid_size < 5:
        raise ValueError("grid_size must be at least 5")

    lp_lo, lp_hi = math.log(p_bounds[0]), math.log(p_bounds[1])
    lq_lo, lq_hi = math.log(q_bounds[0]), math.log(q_bounds[1])
    cur = (lp_lo, lp_hi, lq_lo, lq_hi)
    best = (math.inf, 0.0, 0.0, 0.0)
    for _ in range(refinements + 1):
        lp = np.linspace(cur[0], cur[1], grid_size)
        lq = np.linspace(cur[2], cur[3], grid_size)
        sse, m = _profile_sse(np.exp(lp), np.exp(lq), tt, yy)
        sse = np.where(np.isfinite(sse) & (m > 0), sse, np.inf)
        i, j = np.unravel_index(int(np.argmin(sse)), sse.shape)
        if sse[i, j] < best[0]:
            best = (float(sse[i, j]), float(lp[i]), float(lq[j]), float(m[i, j]))
        # Re-centre on the best point found so far, two grid steps each way.
        step_p = 2.0 * (lp[1] - lp[0])
        step_q = 2.0 * (lq[1] - lq[0])
        cur = (
            max(lp_lo, best[1] - step_p),
            min(lp_hi, best[1] + step_p),
            max(lq_lo, best[2] - step_q),
            min(lq_hi, best[2] + step_q),
        )
    if not math.isfinite(best[0]):
        raise ValueError("could not fit a Bass curve to the supplied data")

    sse_best, p_hat, q_hat, m_hat = best[0], math.exp(best[1]), math.exp(best[2]), best[3]
    sst = float(np.sum((yy - yy.mean()) ** 2))
    r2 = 1.0 - sse_best / sst if sst > 0 else float("nan")
    return BassFit(
        p=p_hat,
        q=q_hat,
        m=m_hat,
        sse=sse_best,
        r_squared=r2,
        peak_time=bass_peak_time(p_hat, q_hat),
        n_obs=int(tt.size),
    )
