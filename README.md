# zone-absorption-sim

Tenant absorption, occupancy and employment simulation for industrial parks
and economic zones.

`absorption` is a small Python package and command-line tool that answers
planning questions such as:

- How quickly is the serviced land in a phased zone likely to be taken up?
- For how many years will released land sit substantially idle?
- How many direct jobs are on site by year 5 and year 10, and how uncertain
  is that number?
- What do a late power connection or a different lease price do to all of
  the above?

## The problem it addresses

Industrial parks and economic zones commit large amounts of land and
infrastructure capital years before tenants arrive. When land is released
faster than tenants absorb it, serviced plots stand empty, jobs arrive later
than promised and lease income falls short of what was assumed. Phasing,
pricing and infrastructure-timing decisions are often made on a single
deterministic take-up line. This tool replaces that line with an explicit,
reproducible stochastic model so that the range of outcomes (P10 / P50 / P90)
and the effect of specific risks can be examined before commitments are made.

It is a planning aid, not a forecast: the results are only as good as the
demand, sector and timing assumptions supplied by the user.

## Install

Requires Python 3.10 or newer and NumPy.

```bash
git clone https://github.com/mkajahid72/zone-absorption-sim.git
cd zone-absorption-sim
pip install -e .
```

To run the tests: `pip install pytest` and then `python -m pytest -q`.

## Quickstart

> **The example inputs are synthetic.** Everything in `examples/` was made up
> to illustrate the input format. It does not describe any real zone, market
> or tenant, and the outputs below are not findings about any real place.

### Simulate

```bash
absorption simulate examples/zone.json --replications 2000 --seed 7
```

Output of that command on the bundled synthetic example:

```text
Zone: Illustrative Zone 1 (synthetic)
Total leasable area: 200.0 ha in 3 phase(s); horizon 15 years; 4 periods/year
Demand model: Bass diffusion (p=0.02, q=0.38, m=120 tenants)
Replications: 2000; seed: 7

Base case - year-end medians (occupancy = share of released land)
Year  Released  Absorbed  Occ% P10  Occ% P50  Occ% P90  Tenants      Jobs   Revenue/yr
--------------------------------------------------------------------------------------
   1      60.0       2.9       0.0       4.9      14.3        1        82       59,379
   2      60.0      11.3       7.3      18.8      34.5        5       440      282,826
   3      60.0      22.3      21.0      37.2      57.7       10     1,107      654,723
   4     140.0      37.5      17.2      26.8      37.5       16     2,038    1,121,811
   5     140.0      55.7      28.9      39.8      52.5       24     3,265    1,749,159
   6     140.0      78.4      43.0      56.0      71.1       34     4,761    2,503,742
   7     200.0     103.7      42.2      51.8      63.4       44     6,542    3,383,421
   8     200.0     130.4      54.2      65.2      77.2       56     8,551    4,325,151
   9     200.0     154.6      65.9      77.3      89.3       66    10,555    5,248,268
  10     200.0     175.1      76.0      87.5      98.7       75    12,403    6,039,701
  11     200.0     189.9      83.3      95.0      99.7       80    13,782    6,670,407
  12     200.0     194.7      88.6      97.3      99.8       83    14,609    6,975,739
  13     200.0     194.4      89.9      97.2      99.7       84    14,956    7,018,538
  14     200.0     191.7      88.9      95.8      99.4       83    15,017    6,972,538
  15     200.0     186.7      86.1      93.4      98.5       82    14,910    6,846,614

[Base]
  Years to 80% of total area occupied (P10/P50/P90): 8.25 / 9.25 / 10.50   (reached in 99.9% of runs)
  Years with released land below 50% occupied (P10/P50/P90): 4.50 / 6.25 / 7.50
  Direct jobs at year 5 (P10/P50/P90): 2,288 / 3,265 / 4,450
  Direct jobs at year 10 (P10/P50/P90): 10,605 / 12,403 / 14,231
  Final occupancy of released land, % (P10/P50/P90): 86.1 / 93.4 / 98.5
  Final tenants (P10/P50/P90): 75 / 82 / 88
  Cumulative lease revenue (P10/P50/P90): 54,629,950 / 59,636,585 / 64,810,913
  Mean enquiries / turned away for lack of land: 113.3 / 5.1

[Delayed power connection]
  Years to 80% of total area occupied (P10/P50/P90): 10.25 / 11.25 / 12.50   (reached in 99.8% of runs)
  Years with released land below 50% occupied (P10/P50/P90): 8.00 / 8.75 / 9.50
  Direct jobs at year 5 (P10/P50/P90): 572 / 1,097 / 1,837
  Direct jobs at year 10 (P10/P50/P90): 6,983 / 8,601 / 10,253
  Final occupancy of released land, % (P10/P50/P90): 90.4 / 97.2 / 99.7
  Final tenants (P10/P50/P90): 77 / 84 / 90
  Cumulative lease revenue (P10/P50/P90): 41,104,568 / 46,088,420 / 50,996,172
  Mean enquiries / turned away for lack of land: 106.2 / 4.3

[Lower pricing (-15%)]
  Years to 80% of total area occupied (P10/P50/P90): 7.00 / 7.75 / 8.50   (reached in 100.0% of runs)
  Years with released land below 50% occupied (P10/P50/P90): 3.25 / 4.50 / 5.25
  Direct jobs at year 5 (P10/P50/P90): 3,395 / 4,549 / 5,854
  Direct jobs at year 10 (P10/P50/P90): 13,323 / 14,768 / 16,202
  Final occupancy of released land, % (P10/P50/P90): 78.0 / 86.2 / 93.3
  Final tenants (P10/P50/P90): 69 / 77 / 85
  Cumulative lease revenue (P10/P50/P90): 53,616,046 / 57,064,271 / 60,333,507
  Mean enquiries / turned away for lack of land: 118.1 / 8.8

Scenario comparison (same seed for every scenario)
Scenario                  T-target P50  Underused yrs P50    Jobs yr 5 P50   Jobs yr 10 P50     Revenue P50
-----------------------------------------------------------------------------------------------------------
Base                              9.25               6.25            3,265           12,403      59,636,585
Delayed power connection         11.25               8.75            1,097            8,601      46,088,420
Lower pricing (-15%)              7.75               4.50            4,549           14,768      57,064,271
```

Add `--json out.json` to save the scenario summaries and `--csv paths.csv` to
save per-period P10/P50/P90 paths (absorbed land, occupancy, tenants, jobs,
revenue) for every scenario.

### Calibrate Bass parameters from observed take-up

```bash
absorption fit examples/takeup.csv
```

```text
Bass fit to 12 observations from examples/takeup.csv
  p (innovation)       = 0.02302
  q (imitation)        = 0.41754
  m (market potential) = 66.13
  peak take-up time    = 6.58
  SSE = 23.6655; R^2 = 0.9952

     t   observed     fitted   residual
     1       4.00       1.86       2.14
     2       4.00       4.55      -0.55
     3       9.00       8.31       0.69
     4      13.00      13.31      -0.31
     5      20.00      19.58       0.42
     6      27.00      26.82       0.18
     7      33.00      34.47      -1.47
     8      42.00      41.82       0.18
     9      47.00      48.27      -1.27
    10      57.00      53.48       3.52
    11      57.00      57.42      -0.42
    12      59.00      60.26      -1.26
```

(The synthetic take-up series was generated from a Bass curve with p = 0.025,
q = 0.42, m = 64 plus rounding and noise, so the fit lands close to those
values.)

### Python API

```python
from absorption import load_config, simulate, summarise, fit_bass

config, scenarios = load_config("examples/zone.json")
result = simulate(config, replications=2000, seed=7)
print(summarise(result)["time_to_target_years"])

fit = fit_bass([1, 2, 3, 4, 5, 6, 7, 8], [2, 5, 9, 15, 22, 30, 37, 42])
print(fit.p, fit.q, fit.m)
```

## Methods

Time advances in fixed periods of length `dt = 1 / periods_per_year` years.
All replications share the same inputs and differ only in their random draws.

### Land release

Each phase releases `area_ha` of leasable land at its `year`. Released land
`A(t)` is the sum of all phases released by `t`; total planned area is
`A_total`.

### Demand multiplier

Infrastructure readiness `r(t)` is a step function in `[0, 1]`. Pricing enters
through a constant-elasticity factor. The combined demand multiplier is

```
g(t) = r(t) * price_index ^ (-elasticity)
```

### Tenant arrivals

**Bass diffusion** (`"model": "bass"`). Cumulative adoption fraction:

```
F(t) = (1 - exp(-(p + q) t)) / (1 + (q / p) exp(-(p + q) t))
```

with innovation coefficient `p`, imitation coefficient `q` and market
potential `m` (prospective tenants, rounded to a whole number). The peak
take-up rate occurs at `t* = ln(q / p) / (p + q)` when `q > p`.

To let readiness and price slow down or speed up diffusion without discarding
demand, the curve is evaluated on an *effective diffusion clock*
`tau_k = sum_{j<k} g_j * dt`. In period `k` each prospective tenant that has
not yet arrived does so with probability

```
h_k = (F(tau_k + g_k dt) - F(tau_k)) / (1 - F(tau_k))
```

so arrivals in the period are `Binomial(m - N_k, h_k)`, where `N_k` is the
number that has already arrived. Cumulative arrivals never exceed `m`, and
with `g = 1` their expected value is exactly `m F(t)`.

**Poisson process** (`"model": "poisson"`). Arrivals in period `k` are
`Poisson(rate_per_year * g_k * dt)`. There is no seasonality and no market
ceiling.

### Tenant attributes

Each arriving tenant draws a sector with probability equal to the sector
`share`, and a plot size from a lognormal distribution with mean
`mean_size_ha` and log-standard deviation `size_sigma`:

```
size = exp(mu + sigma * Z),   mu = ln(mean_size_ha) - sigma^2 / 2,   Z ~ N(0, 1)
```

clipped to `[plots.min_ha, plots.max_ha]`. The tenant is placed if
`size <= A(t) - occupied land`; otherwise the enquiry is turned away and
counted.

### Exit and renewal

At the start of each period an active tenant exits with probability
`1 - exp(-exit_hazard * dt)`. When a lease reaches the end of its term it is
renewed for another term with probability `renewal_probability`; otherwise
the tenant leaves. Land vacated by exits can be re-let.

### Jobs and revenue

A tenant aged `a` years (measured at the end of the period) employs

```
jobs = size * jobs_per_ha * min(1, a / ramp_years)
```

and pays `size * rent_per_ha_year * price_index * dt` in each period.

### Reported measures

- **Occupancy %** in the per-period output is occupied land divided by land
  released so far.
- **Time to target** is the first period end at which occupied land reaches
  `occupancy_target * A_total` (share of the *total planned* area, so that an
  early small phase filling up does not count). Percentiles are order
  statistics over all replications, with "not reached within the horizon"
  ranked after every finite time and reported as `not reached`.
- **Years of underutilisation** is the number of years in which land is on
  the market and occupancy of released land is below
  `underutilisation_threshold`.
- **Jobs at year Y** is direct employment at the end of year `Y`.
- P10 / P50 / P90 are percentiles across replications.

### Scenario comparison

Each scenario deep-merges its `overrides` onto the base configuration and is
simulated with the same seed as the base case, so differences between
scenarios are less affected by random noise.

### Bass calibration

`fit_bass(t, y)` minimises `sum_i (m F(t_i; p, q) - y_i)^2`. For fixed
`(p, q)` the best `m` has the closed form `m = sum(F y) / sum(F^2)`, so the
search is two-dimensional: a log-spaced grid over `(p, q)` followed by
repeated re-centring and narrowing of the grid around the best point.

## Input reference

### Zone configuration (JSON)

Keys beginning with `_` (for example `"_note"`) are ignored everywhere.

| Field | Required | Meaning |
|---|---|---|
| `name` | no | Label used in reports. |
| `horizon_years` | yes | Length of the simulation in years. |
| `periods_per_year` | no (4) | Time steps per year. |
| `phases[]` | yes | `year` (release time, years from start) and `area_ha` (leasable hectares). |
| `demand.model` | yes | `"bass"` or `"poisson"`. |
| `demand.p`, `demand.q`, `demand.m` | bass | Innovation, imitation, market potential (tenants, at least 1). |
| `demand.rate_per_year` | poisson | Enquiries per year at full readiness and reference price. |
| `infrastructure.readiness[]` | no (always 1) | Steps of `year` and `level` in `[0, 1]`; the level is 0 before the first step. |
| `pricing.price_index` | no (1.0) | Lease price relative to the reference price. |
| `pricing.elasticity` | no (1.0) | Price elasticity of demand (non-negative). |
| `plots.min_ha`, `plots.max_ha` | no | Bounds on plot size. |
| `metrics.occupancy_target` | no (0.8) | Share of total area used for time-to-target. |
| `metrics.underutilisation_threshold` | no (0.5) | Occupancy of released land below which a period counts as underutilised. |
| `metrics.job_years` | no ([5, 10]) | Years at which jobs are reported. |
| `sectors[]` | yes | See below; `share` values must sum to 1. |
| `scenarios[]` | no | `name` and `overrides` (objects merge key by key; lists and numbers are replaced). |

Sector fields:

| Field | Required | Meaning |
|---|---|---|
| `name` | yes | Unique sector label. |
| `share` | yes | Probability that an arriving tenant belongs to the sector. |
| `mean_size_ha` | yes | Mean plot size in hectares. |
| `size_sigma` | no (0) | Log-standard deviation of plot size; 0 gives a fixed size. |
| `jobs_per_ha` | yes | Direct jobs per occupied hectare at full operation. |
| `ramp_years` | no (0) | Years to reach full employment (linear ramp). |
| `rent_per_ha_year` | no (0) | Lease rate at the reference price, any currency. |
| `lease_term_years` | no (no expiry) | Lease length. |
| `renewal_probability` | no (1) | Probability of renewing at expiry. |
| `exit_hazard` | no (0) | Annual hazard of leaving before expiry. |

### Take-up file for `absorption fit` (CSV)

A header row with a time column (`t`, years since launch) and a cumulative
take-up column (`cumulative`). Other column names can be selected with
`--time-col` and `--value-col`. Lines starting with `#` are ignored. At least
four observations are required.

## Limitations and assumptions

- The model is a simplified abstraction. It has not been calibrated to, or
  validated against, any particular zone; users must supply and defend their
  own parameters.
- Demand is exogenous apart from the readiness and price multipliers. There
  is no competition between zones, no macroeconomic cycle and no seasonality.
- Readiness and price act only on the timing of arrivals (and price on
  revenue). In Bass mode the market potential `m` is not changed by price.
- Land is treated as one divisible pool: there is no plot geometry, no
  sector zoning and no waiting list. A tenant that does not fit when it
  arrives is lost.
- Plot sizes are independent lognormal draws; tenants do not expand or
  contract after arrival.
- Exits are independent across tenants; there are no anchor-tenant or
  clustering effects beyond the Bass imitation term.
- Only direct on-site jobs are counted, with a linear ramp-up. Indirect and
  induced employment are out of scope.
- Revenue is undiscounted lease income with no escalation, incentives,
  vacancy costs or capital costs.
- Bass calibration needs observations that extend beyond the inflection of
  the take-up curve to pin down `m`; with early data only, the estimate of
  `m` is weakly identified. The fit is ordinary least squares on cumulative
  values and provides no confidence intervals.

## Licence

MIT. See [LICENSE](LICENSE). Copyright (c) 2026 MKA Shahinoor Rahman Jahid.

## Citation

See [CITATION.cff](CITATION.cff).
