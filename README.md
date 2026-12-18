# QUANT EDGE | Derivatives Research v4.1.3

A compact derivatives research workspace using Streamlit and the original quantitative engine (BSM, binomial, Monte Carlo, Heston, Merton, volatility estimates, sensitivities, strategy, hedging, futures, VaR and walk-forward proxy backtesting).

## Local preview (Windows / your existing Anaconda environment)

Open **Anaconda PowerShell Prompt**, then:

```powershell
conda activate quantedge
cd "C:\path\to\QuantEdge-Pro"
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Substitute the actual path of your local repository. If the previous local app is still running, stop it with Ctrl+C or use `python -m streamlit run app.py --server.port 8502`. No new Conda environment is needed if you already created `quantedge` for v4.0. For other systems use the same pip and Streamlit commands from the project directory. Nothing is pushed to GitHub by running these commands.

## v4.1.3 workspace

- Compact instrument header, exchange/currency/sector where returned, prominent branded masthead, enlarged search and action buttons, left-aligned icon navigation, spaced source/status labels and a first-screen KPI row.
- Overview: expandable contract and model assumptions, candlestick/line and volume plots before the four working analytical module cards. Chart range controls, watchlist, source monitor and CSV snapshot remain functional.
- Option chain: v3 NSE expiry discovery and chain retrieval with legacy fallback, existing Yahoo and CBOE fallbacks, premium basis/missing quote handling, calls/puts filter, heatmap for returned premium, model IV, volume and OI where the source supplies them.
- Volatility: interactive smile, ATM term structure, heatmap and 3D surface from actual returned or explicitly modelled grid points; no extrapolation into missing cells.
- Portfolio Greeks: same-underlying multi-leg option exposures with signed contracts, per-contract units supplied by the user, model volatility, per-unit BSM Greeks scaled by position size, constant-time/IV spot shock, leg removal and CSV export.
- Compare: up to six tickers, matched daily history dates, local-currency rebased returns and annualised volatility, daily return correlation and CSV export. This is not FX-adjusted investment performance.
- History: explicitly save immutable summaries of the current analysis, review within the current session, export/archive CSV and restore an exported archive on demand. Session scoped, not a shared SQLite database or permanent account-level storage; previously bundled database files are unchanged.
- Report: source-aware paginated PDF research snapshot, detailed Markdown report, styled Excel workbook with pricing, Greeks, underlying risk, stress and backtest sheets.

## Data and assumptions

- Underlying quotes use NSE India, Yahoo Finance and existing Stooq fallback. The retrieval timestamp is not an exchange quote timestamp. Data is fetched on demand, not a streaming feed. Historical results may be cached for five minutes.
- Options: the application tries NSE's expiry discovery and newer web option-chain endpoints (up to six listed expiries), then the legacy NSE endpoint where available; Yahoo and the US CBOE delayed feed remain fallbacks. Public website endpoints are best effort and can be blocked, changed, or rate-limited. The app does not bypass access restrictions.
- When the providers do not return a usable listed chain, the interface displays a **model scenario**, not a market chain. Dates, strikes and premiums are generated for research only. Market IV, market open interest, market volume, bid/ask and market quote are not asserted; scenario premiums are revalued when risk-free/dividend assumptions change. The heatmap is explicitly labelled a scenario.
- The benchmark follows **quote currency** (not the company's accounting/reporting currency). INR uses the RBI 91-day Government of India Treasury-bill auction cut-off from its public press release listing. A bundled fallback is the 6.1342% observation from 16 Dec 2026, [RBI press release](https://www.rbi.org.in/scripts/BS_PressReleaseDisplay.aspx?prid=64204), labelled with its date; only observations no older than 45 days are eligible. USD uses a recent Yahoo Finance ^IRX 13-week Treasury-bill yield proxy. These are short-term proxies, not maturity-matched zero curves. Other quote currencies or unavailable/stale references require a manual currency-specific assumption. No silent US-rate substitution.
- The dividend assumption uses a returned trailing annual cash dividend divided by the quote where the units are suitable. Explicit provider-reported zero is distinct from unavailable information; when unavailable the model assumption of zero is disclosed and editable.
- Prices and risk estimates are models, not executable quotes. The app uses a contract's implied volatility if it can be solved, so the BSM-vs-quote gap is not independent evidence of mispricing. VaR / expected shortfall use historical underlying returns and configured underlying notional; the multi-leg scenario is not portfolio VaR or realised P&L.
- Heston is opt-in because calibration can be slow. Historical option IV series are not supplied, so IV rank is not computed. Model-free IV and smile calculations depend on provider quote coverage. The walk-forward backtest is a volatility proxy, not a historical options-trading simulation.
- For educational and research use only.

## Testing
```bash
python -m pip install pytest
python -m pytest -q tests
```
AppTest uses deterministic fixture data only in tests. Tests cover card navigation, retained instrument snapshot, watchlist, chain, 3D surface, comparison, portfolio Greeks, history, report, synthetic data and manual-rate behavior. Source unit tests cover missing dividends, scoped/stale INR benchmarks and parsing exchange rows. These tests do not establish the availability of actual exchange/provider endpoints or rendered visual appearance.

## Deployment
Use the existing repository and hosted Streamlit app only after previewing locally. See DEPLOYMENT.md. This version includes the new `qe_market.py` module, which must be copied along with `app.py` and requirements.
