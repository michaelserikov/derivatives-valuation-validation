# Validation notes on the capital view (v0.2)

Scope: `src/dvv/frtb.py` (sensitivities-based method), `src/dvv/bankbook.py` (economic value, net interest income, internal capital). Research study with an illustrative bank; amounts in million EUR unless stated.

## Checks

| Check | Result |
|---|---|
| Tenor correlations against the published table (17 pairs, rounded to 0.1%) | equal |
| Bucket and cross-bucket aggregation, scenario correlations, negative-sum rule | equal to hand calculations |
| Revaluation in the capital module against the VaR portfolio | equal within 1e-6 EUR |
| Parallel DV01 on regulatory tenors against the risk report | 6,060 against 6,071 EUR per bp; the regulatory grid has no 7-year node |
| Doubling the portfolio doubles the charge; a swap has no vega or curvature; a bought option has no curvature charge | holds |
| Shocked bond value against QuantLib | equal within 1e-9 |
| Zero shock gives zero change of economic value; income change against a hand example | holds |
| Simulated credit loss against the closed form for a granular portfolio | 52.0 against 51.9 |

## Findings

| Severity | Finding | Consequence |
|---|---|---|
| High | Stable share and average life of sight deposits are assumed. With the base-case hedge the worst economic loss moves between 4% and 31% of Tier 1. | Estimate the behaviour from deposit data, set the hedge for a range of assumptions and limit the average life. |
| High | No swap notional meets the limits for economic value and for income together (at least 370 against at most 300). | Shorten the fixed-rate assets or lengthen the funding; do not report a hedge as sufficient on one measure only. |
| Medium | Prepayment reacts to rates by an assumed factor. A stronger reaction (0.5 and 2.0 instead of 0.8 and 1.2) raises the loss for rates up from 51% to 57% of Tier 1. | Calibrate on loan data by rate incentive. |
| Medium | The annual rate risk is a normal scaling of daily moves (89.8 at 99.9%). The worst twelve months from 2016 to 2026 would have cost 85.8, so the figure is close to an event of ten years and not of a thousand. | Use longer history or stressed scenarios. |
| Medium | The aggregation correlation is assumed; use of Tier 1 without the hedge runs from 70% (zero correlation) to 100% (addition). | Report addition as the main figure and diversification as a sensitivity. |
| Low | Commercial margins, equity repo rate, default risk charge and residual risk add-on are left out. | Add before any comparison with a reported requirement. |
