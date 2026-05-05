# Quantile-on-Quantile Connectedness: VIX and Global Stock Markets

## Overview

This repository replicates the main empirical analysis from the paper on quantile-on-quantile connectedness between the CBOE VIX index and 40 global stock markets using rolling bivariate Quantile VAR (QVAR) systems.

## Experiments

### Exp 1 – Main Replication
Rolling bivariate QVAR connectedness between VIX and 40 global stock markets over a 9×9 quantile grid with a 252-observation rolling window.

### Exp 2 – Robustness: Cross-Quantilogram
Cross-quantilogram dependence between VIX and selected stock markets using the Han et al. (2016) framework.

### Exp 3 – Sensitivity: 504-Observation Window
Re-estimation of the full quantile-on-quantile connectedness framework with a 504-observation rolling window.

## Repository Structure

```
repo/
├── data/
│   ├── raw/          # Downloaded raw data
│   └── processed/    # Aligned weekly levels and returns
├── src/
│   ├── data/         # Data loaders and alignment logic
│   ├── models/       # QVAR estimation, lag selection, cross-quantilogram
│   ├── connectedness/ # MA recursion, GFEVD, spillover metrics
│   └── plots/        # Heatmaps and visualization utilities
├── exp/              # Experiment runner scripts
├── tests/            # pytest unit and integration tests
├── results/          # Artifacts: tables, plots, RESULTS.md
├── logs/             # Replication log and assumption tracking
└── AGENTS.md         # Repository-specific knowledge
```

## Setup

```bash
pip install -r requirements.txt
```

## Data

Data is downloaded from Yahoo Finance (documented deviation from Refinitiv Eikon/LSEG). Weekly closing prices are used directly from the vendor.

Set `MASSIVE_TOKEN` environment variable if using the Massive API.

## Running Experiments

```bash
# Main replication (Exp 1)
python exp/exp1_main_replication.py

# Robustness cross-quantilogram (Exp 2)
python exp/exp2_cross_quantilogram.py

# Sensitivity 504-window (Exp 3)
python exp/exp3_sensitivity_504.py
```

## Running Tests

```bash
pytest tests/ -v
```

## Results

See `results/RESULTS.md` for a summary of findings.

## Replication Notes

- **Data source deviation**: Yahoo Finance used instead of Refinitiv Eikon/LSEG.
- **Weekly observation count**: The paper reports 1054 observations for Jan 1995–Oct 2023, which is inconsistent with weekly frequency (~1503 weeks). The replication uses the actual weekly dates available.
- **Rolling window labeling**: The paper labels 252 observations as "1 year" and 504 as "2 years", which is inconsistent with weekly frequency. The numerical values 252 and 504 are used exactly.
- **Lag search range**: BIC-based selection over lags 1–4 per rolling window.
- **GFEVD formula**: Standard generalized FEVD (Pesaran & Shin 1998) adapted for quantile setting.
