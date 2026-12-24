# Derivatives valuation and independent validation

Research study on public data: interest rate, FX and equity derivatives priced from scratch in Python and validated independently against QuantLib. The curves are government-curve proxies, not OIS or swap quotes. Volatilities, dividend yield and hazard rates are assumed. This is not a valuation, audit or trading tool.

## Question

Can a small library of pricers written from scratch (swaps, caps and floors, swaptions including a Bermudan on Hull-White, FX and equity options, a barrier option) be shown to agree with an independent implementation, and what do the results mean for market risk, counterparty risk and hedge accounting of a simple portfolio?

## Data

- ECB Data Portal: euro area AAA government curve (Svensson parameters and spot rates), Euro STR, Euribor 6M (monthly), EUR/USD reference rate. The series metadata state "Svensson model - continuous compounding" (field TITLE_COMPL of the series YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y); the rebuilt spot rates equal the published ones to better than 1e-6 percentage points.
- US Treasury par yield curve (daily, 2016 to 2026), bootstrapped to zero rates.
- FRED: S&P 500 (S&P Dow Jones Indices, via FRED; last ten years) and VIX (Cboe, CBOE Volatility Index: VIX, retrieved from FRED, Federal Reserve Bank of St. Louis). The S&P 500 series is copyrighted and is not included in the repository: `scripts/01_download.py` fetches it, and CI downloads it before the tests.
- Assumed, not observed: EUR cap and swaption normal volatility 80 bp flat (50 and 120 bp as sensitivity), shifted Black volatility 14% with a 3% shift, FX volatility from 1-year realised EUR/USD volatility, equity volatility from the VIX level, dividend yield 1.3%, hazard rates 100 bp (counterparty) and 60 bp (own), recovery 40%.
- The other raw CSV files are in `data/raw`, so the tests need only the S&P 500 download.

## Methods

1. Curves: Svensson zero curve, shifted in parallel to the Euro STR (discount curve); projection curve for Euribor 6M from the Euribor 6M basis; USD curve bootstrapped from par yields.
2. Instruments from scratch: IRS, caps and floors (shifted Black and Bachelier), European swaptions (Bachelier), Hull-White one-factor (Jamshidian, trinomial tree, Longstaff-Schwartz) for a Bermudan payer swaption, FX forward and Garman-Kohlhagen options, Black-Scholes options, an up-and-out call by Monte Carlo with a Brownian bridge correction.
3. Independent validation: QuantLib benchmark with identical discount factors, put-call and cap-floor parity, analytic Greeks against bumps, convergence, stress tests (`reports/validation_report.md`).
4. Market risk: constant-maturity portfolio, DV01 and key-rate DV01, 1-day 99% historical-simulation VaR and 97.5% expected shortfall by full revaluation, Kupiec and Christoffersen backtests, P&L explain.
5. CVA and DVA of a 10-year swap with Hull-White exposure.
6. IFRS 9 cash flow hedge effectiveness (hypothetical derivative method, dollar offset, regression) and an IFRS 13 fair value level table. IFRS 9 has no 80-125% bright line (that was IAS 39); the measures are quantitative evidence only.

## Results

<!-- RESULTS START -->
| Item | Value |
|---|---|
| Valuation date | 2026-12-15 |
| 5y / 10y EUR par swap rate | 3.1371% / 3.3766% |
| 5y ATM cap, 80 bp normal vol (EUR on 10 m) | 202,492 |
| Payer swaption 1y5y ATM (EUR on 10 m) | 143,394 |
| Hull-White a / sigma | 0.0194 / 82.5 bp |
| Bermudan payer swaption 1y5y: tree / Longstaff-Schwartz / QuantLib (EUR) | 214,437 / 214,508 / 214,911 |
| EUR/USD 1y forward | 1.0940 |
| S&P 500 1y ATM call / put (USD) | 793.17 / 571.15 |
| Automated validation checks passed | 94 of 94 |
| 99% VaR exceptions (expected) | 33 of 2229 days (22.3) |
| Kupiec p-value / Christoffersen p-value | 0.033 / 0.319 |
| CVA / DVA of 10y payer IRS (EUR) | 16,653 / 5,337 |
| Hedge regression slope / R2 | 1.0006 / 0.99998 |
<!-- RESULTS END -->

All tables are in `results/summary.md`; the validation report is `reports/validation_report.md`; figures are in `reports/figures`.

## Validation summary

All checks listed in the validation report passed, with these findings that stay open: the discount curve is a government proxy, the volatilities are assumed, the VaR model has more exceptions than expected over the whole period (Kupiec test rejects at 5%), and the Hull-White tree converges slowly from below. See sections 5 and 6 of the report.

## v0.2: capital view (FRTB standardised approach, banking book rates, internal capital)

`scripts/09_capital.py`, `src/dvv/frtb.py`, `src/dvv/bankbook.py`, report `reports/capital_report.md`, results `results/capital.json`.

**Trading book, FRTB sensitivities-based method** (Basel MAR21; delta, vega and curvature for rates, FX and equity under three correlation scenarios). The portfolio of the study needs 3.14 m EUR, against a one-day 99% VaR of 0.28 m EUR and a ten-day scaled 97.5% expected shortfall of 0.92 m EUR.

| Component, thousand EUR (low correlations, binding) | Delta | Vega | Curvature |
|---|---|---|---|
| Interest rates (EUR, USD) | 678 | 143 | 232 |
| FX | 538 | 216 | 0 |
| Equity | 579 | 753 | 0 |

- The index put alone needs more capital for vega than for delta. Bought options carry no curvature charge; the sold swaption does.
- The three correlation scenarios differ by only 0.3%, because risk classes are added without diversification.

**Banking book, supervisory outlier test** (six shocks for EUR, change of economic value and of one-year net interest income) for an illustrative balance sheet of 1.8 bn EUR with 150 m EUR of Tier 1.

![EVE under six shocks and the cost of the hedge](reports/figures/irrbb.png)

- **Without a hedge the bank is an outlier:** rates up by 200 bp cost 51% of Tier 1 (limit 15%), mostly on fixed-rate mortgages.
- **The two limits conflict.** The economic value needs a payer swap of at least 370 m EUR, while the income limit (5%) allows at most 300 m EUR. No notional meets both, so the balance sheet has to change, not only the hedge.
- **The deposit assumption matters as much as the hedge.** With the swap that is best for the base case (540 m EUR), the worst loss is between 4% and 31% of Tier 1 when the stable share of sight deposits and its average life vary (40 to 80%, 2.5 to 6.5 years). The largest loss appears where deposits are assumed to be longest: the bank is then over-hedged.

**Internal capital, one year at 99.9%.** Credit risk from a simulated one-factor portfolio is 54.6 m EUR against 51.9 m from the closed form (100 corporate borrowers instead of infinitely many); rates 89.8 m unhedged and 21.4 m hedged; trading 6.0 m. Simple addition uses 100% of Tier 1 without the swap and 55% with it. Zero correlation instead of addition would lower this to 70% and 39%, so the correlation is a decision to be reported and not a detail.

Shock shapes, EUR sizes and the post-shock floor follow the EBA final draft standards (EBA/RTS/2022/10). That draft set the income threshold at 2.5%; the 5% used here is the adopted value according to secondary sources, the Official Journal text was not checked. Recalibrated shocks proposed later are not used. Balance sheet, client behaviour, credit parameters and correlations are assumptions. Not covered: default risk charge, residual risk add-on, equity repo rate. A research study, not a regulatory calculation.

## Limitations

Research study on public data. Government-curve proxies instead of OIS or swap curves, assumed volatilities and hazard rates, no volatility smile, no holiday calendars, no market quotes. The Excel workbook is recalculated with the Python `formulas` library, not with Excel or LibreOffice. Not an audit, a valuation of any real position, an assessment of IFRS compliance or a trading system.

## How to run

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # Windows; use .venv/bin/python on Linux
cd scripts
python 01_download.py     # optional: refreshes data/raw from the public sources
python 02_curves.py
python 03_price.py
python 04_validate.py
python 05_risk.py
python 06_accounting.py
python 07_excel.py
python 08_report.py
python 09_capital.py      # v0.2, uses results/risk.json
cd ..
pytest -q
```

Code: MIT licence. Data keep the licences of their sources.
