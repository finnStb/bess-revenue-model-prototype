# Backtesting & Simulation Modes

How to interpret revenue results. Critical for Telis-style project evaluation.

Related: `knowledge/markets.md`, `configs/default.yaml`, `src/case_config.py`

---

## Two questions — do not mix them

| Question                                                                | Mode                      | Answer type                         |
| ----------------------------------------------------------------------- | ------------------------- | ----------------------------------- |
| How much value is **in the price volatility** technically?              | `oracle_upper_bound`      | Upper bound                         |
| What was **plausibly tradable** with information available at the time? | `naive_forecast_backtest` | Realistic baseline (forecast error) |

Always report **both** when possible:

```text
Oracle Revenue      = maximum with perfect knowledge
Realistic Revenue   = dispatch on forecast, settle on actual prices
```

If realistic ≈ oracle → be skeptical (bug or too-good forecast).

---

## Mode A: `oracle_upper_bound` (current implementation)

**What it does:**

```text
Input:    historical realized Day-Ahead prices (SMARD)
Optimize: full horizon with perfect foresight
Assume:   trade at final clearing prices (price-taker at actual DA price)
Output:   theoretical maximum arbitrage revenue
```

**What SMARD prices are:**

- Realized **Day-Ahead auction clearing prices** (DE-LU), not forecasts
- Published after gate closure — using them for optimization = **ex-post / lookahead**

**Implicit optimistic assumptions:**

- Know all DA prices before gate closure
- Execute exactly at clearing price (no bid curve, no rejection)
- No forecast error, no intraday correction
- Perfect dispatch execution

**Good for:**

- Model validation (SoC, constraints, economics plumbing)
- Comparing battery sizes / durations
- Technical revenue potential in historical volatility
- First project screening: "is there enough spread in the market?"

**Not good for:**

- Claiming achievable live trading revenue
- Stakeholder numbers without disclaimer
- Replacing a causal trading backtest

**Case + mode (current):**

```text
configs/default.yaml     → battery, costs, window, forecast defaults
main.py --mode oracle    → sets simulation.mode = oracle_upper_bound, cyclic_soc=true
main.py --mode naive     → sets simulation.mode = naive_forecast_backtest, cyclic_soc=false
```

Or in code: `case_config.with_oracle_upper_bound()` / `with_naive_forecast_backtest()`.

**Files:** `configs/default.yaml`, `src/case_config.py`, `notebooks/exploration_oracle_upper_bound.py`

---

## Shared assumption: price-taker / perfect DA clearing (Oracle **and** Naive)

**Both implemented modes skip the auction.** They optimize **dispatch quantities** (MW per slot), not bid curves.

**Implicit assumption (document in every report):**

```text
Every optimized MW is cleared at the historical DA clearing price (pay-as-cleared).
No bid rejection, no partial fill, no intraday correction of DA positions.
```

**What this means in real DA terms:**

| Planned action            | Real-world bid to (typically) guarantee clearing      | You receive/pay            |
| ------------------------- | ----------------------------------------------------- | -------------------------- |
| Buy / charge (import)     | Bid at or above expected clearing (often price cap)   | Clearing price if accepted |
| Sell / discharge (export) | Bid at or below expected clearing (often price floor) | Clearing price if accepted |

In hindsight: sales clear if bid ≤ actual clearing; purchases if bid ≥ actual clearing.  
**The model does not simulate bidding** — it assumes you always chose bids that cleared, then settles at SMARD clearing prices.

**Not modeled:**

- Forecast wrong → bid too low to buy / too high to sell → volume not cleared
- Block bids, complex orders, minimum quantities
- Market impact (50 MW is usually negligible in DE-LU — price-taker is a common simplification)

**Valid use:** revenue potential / dispatch benchmark with documented optimism on execution.  
**Invalid use:** full trading simulator or “exactly what our bidding engine would earn”.

Applies to: `oracle_upper_bound`, `naive_forecast_backtest`, and any future forecast mode until bid/auction layer is added.

---

## Mode B: `naive_forecast_backtest` (implemented)

**What it does:**

```text
Warmup:   load history before backtest_start (warmup_load_start) for 72h forecast window
Forecast: same clock-time mean over [auction − 72h, auction) per delivery slot
Optimize: rolling daily MILP on forecast prices (SoC carried over)
Settle:   P&L with actual SMARD DA clearing prices
```

**Causal (realistic):**

- Forecast uses only prices published before D-1 gate closure (~12:00)
- Optimization does not see realized prices for delivery day D

**Still optimistic (same as Oracle for execution):**

- Price-taker: all optimized MW clear at actual clearing price (see section above)
- No intraday re-dispatch if forecast was wrong
- Naive forecast ignores weather, fundamentals, seasonality beyond 3-day slot mean

**Case:** `configs/default.yaml` (forecast block for lookback / auction time)  
**Mode:** `case_config.with_naive_forecast_backtest()` or `main.py --mode naive`  
**Files:** `src/forecast.py`, `src/naive_backtest.py`, `notebooks/exploration_naive_forecast_backtest.py`

---

## Mode C: `forecast_backtest` (planned — richer forecast)

```text
features available until D-1 gate closure
  → price forecast for delivery day D
  → optimize dispatch on forecast
  → settle P&L with actual historical DA prices
```

Architecture split:

```text
price_actual    = historical settlement / backtest truth
price_forecast  = decision input at gate closure
availability_time = when was this information known?
```

Simple forecast stub for v1 realistic backtest:

```text
forecast[t] = historical mean for (hour, weekday, month)
```

Later: weather, load, PV/wind forecasts from SMARD, residual load, fuel/CO2, etc.

---

## Mode D: `rolling_forecast_backtest` / `rolling_horizon` (planned)

Optimize day-by-day (or slot-by-slot) with only past information:

```text
each day D: forecast D from history → optimize → settle with actual D
```

Closer to operational logic. Extension path to intraday re-dispatch.

---

## Day-Ahead information timeline

```text
D-1 before gate closure:
  forecasts (weather, load, renewables) — NOT final DA prices

D-1 after auction (~12:00 CET):
  DA prices for delivery day D are published
  DA bids already submitted — cannot change DA position retroactively

D (delivery):
  intraday can adjust (not modeled yet)
```

Optimizing on final DA prices before gate closure = **lookahead**.

---

## Bidding vs dispatch (subtlety)

See **Shared assumption: price-taker** above for the full disclaimer.

Current models optimize **dispatch** as if optimal quantities always clear at final prices:

```text
forecast → optimize MW per slot → [BIDDING NOT MODELED] → assume cleared → settle at clearing price
```

Real DA requires **bid curves before auction**:

```text
forecast → bid strategy → auction clearing → positions → optional intraday hedge
```

Dispatch-at-actual-price is valid as **revenue potential benchmark**, not as trading simulator.

---

## What professional operators use (context for later data work)

Not a single price — a **trading engine**: forecasts + optimization + risk limits + re-dispatch.

**Day-Ahead decision inputs (priority):**

| Input                               | Role               |
| ----------------------------------- | ------------------ |
| DA price forecast                   | basis for bids     |
| Wind/PV/load/residual load forecast | scarcity driver    |
| Calendar features                   | seasonality        |
| Fuel/CO2, outages, cross-border     | structural drivers |
| Battery SoC, degradation            | feasibility        |
| Risk limits, BK position, reserves  | constraints        |

**Intraday (later):** forecast updates, order book/spreads, DA position, SoC, time-to-delivery, ID3-style indices.

Telis project dev focus: not building full live bot — but architecture should separate `price_actual` vs `price_forecast` vs `availability_time`.

---

## Planned roadmap

```text
v1 (done):  oracle_upper_bound — DA standalone BESS
v2 (done):  naive_forecast_backtest — slot-mean forecast, rolling daily
v3 (next):  better forecasts (SMARD wind/PV/load forecast data)
v4:         intraday adjustment layer
v5:         optional bid/auction clearing layer
```

---

## Anti-patterns

- Presenting oracle revenue as "expected project revenue"
- Hiding price-taker / perfect-clearing assumption in Oracle or Naive results
- Smoothing post-2025-10-01 15-min prices (hides intra-hour opportunity)
- Using `backtest` label without stating perfect foresight
- Mixing forecast and actual in the same optimization input without documenting it
