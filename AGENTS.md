# Repository Knowledge: Quantile-on-Quantile Connectedness

## Project Summary
Replication of quantile-on-quantile connectedness between VIX and 40 global stock markets using rolling bivariate QVAR systems.

## Key Implementation Decisions

### Data
- Yahoo Finance used as data source (deviation from Refinitiv Eikon/LSEG)
- Weekly closing prices via `yfinance` with `interval="1wk"`
- VIX ticker: `^VIX`
- 40 country indices mapped in `src/data/tickers.py`
- Date range: 1995-01-01 to 2023-10-26

### QVAR Implementation
- Custom implementation (no library covers Gabauer-Stenfors QQ-connectedness)
- Equation-by-equation quantile regression via `statsmodels.regression.quantile_regression.QuantReg`
- Lag selection: BIC over lags 1–4 per rolling window
- Quantile grid: {0.1, 0.2, ..., 0.9} → 81 combinations

### GFEVD
- Standard generalized FEVD (Pesaran & Shin 1998) adapted for quantile setting
- Forecast horizon F=4 weeks
- Row-normalized so rows sum to 1
- Validation: rows sum to 1, aggregate TO=FROM, NET sums to zero

### Rolling Windows
- Main (Exp 1): 252 observations
- Sensitivity (Exp 3): 504 observations

### Cross-Quantilogram (Exp 2)
- Han et al. (2016) framework
- Quantile-hit indicator: ψ_τ(y_t - q_τ) = 1[y_t < q_τ] - τ
- Lags: 1–12 weekly
- Significance: Ljung-Box Q statistic

## Module Structure
- `src/data/loader.py` - Data download and preprocessing
- `src/data/tickers.py` - Country-to-ticker mapping
- `src/models/qvar.py` - QVAR estimation
- `src/models/lag_selection.py` - BIC-based lag selection
- `src/models/cross_quantilogram.py` - Cross-quantilogram
- `src/connectedness/gfevd.py` - GFEVD computation
- `src/connectedness/spillovers.py` - TO/FROM/NET metrics
- `src/plots/heatmaps.py` - 9×9 heatmap generation
- `exp/exp1_main_replication.py` - Main experiment
- `exp/exp2_cross_quantilogram.py` - Robustness experiment
- `exp/exp3_sensitivity_504.py` - Sensitivity experiment

## Known Issues / Ambiguities
1. Paper's 1054 observation count inconsistent with weekly 1995-2023 range (~1503 weeks)
2. "1 year" = 252 weekly observations (inconsistent labeling in paper)
3. Exact index tickers not specified in paper
4. Country subset for Exp 2 not fully specified; use top-10 by |correlation| with VIX
5. Lag search range not specified; using 1–4
