# Results: Quantile-on-Quantile Connectedness — VIX and Global Stock Markets

## Overview
Replication of quantile-on-quantile connectedness analysis between the CBOE VIX
and 40 global stock markets using rolling bivariate QVAR.

---

## Experiment 1: Main Replication (Rolling Window = 252)

### Key Metrics
- **Developed markets avg total spillover**: 23.69%
- **Emerging markets avg total spillover**: 14.57%
- **Developed > Emerging**: YES

### Top 10 Countries by Mean Total Spillover
```
    Country     Group   Mean_TS  Stress_TS
Netherlands Developed 28.112297  40.200098
     France Developed 28.081792  39.513511
    Germany Developed 27.546548  39.788255
     Sweden Developed 26.738433  38.991935
        USA Developed 26.212544  45.284090
Switzerland Developed 25.740655  40.259412
      Italy Developed 25.586750  38.482022
      Spain Developed 24.996231  37.618287
    Belgium Developed 24.937913  39.294427
    Finland Developed 24.421388  37.391271
```

### Stress vs Direct Quantile Spillovers
```
    Country     Group  Stress_TS  Direct_TS
Netherlands Developed  40.200098  35.224766
     France Developed  39.513511  34.384942
    Germany Developed  39.788255  34.208969
     Sweden Developed  38.991935  33.338383
        USA Developed  45.284090  12.321573
Switzerland Developed  40.259412  32.931564
      Italy Developed  38.482022  33.009457
      Spain Developed  37.618287  33.126815
    Belgium Developed  39.294427  33.939763
    Finland Developed  37.391271  32.059082
```

---

## Experiment 2: Cross-Quantilogram Robustness

### Selected Countries and Results
```
     Country     Group  Mean_CQ  Stress_CQ  N_Sig
         USA Developed 0.122153   0.248115     23
      Canada Developed 0.101977   0.195537     21
     Ireland Developed 0.089044   0.207812     19
     Hungary  Emerging 0.081756   0.165821     18
       India  Emerging 0.080746   0.119224     19
      Mexico  Emerging 0.075639   0.171840     20
     Austria Developed 0.070308   0.180016     17
      Brazil  Emerging 0.068535   0.185174     19
     Finland Developed 0.059369   0.060646     14
South Africa  Emerging 0.050781   0.094625      9
```

---

## Experiment 3: Sensitivity (Rolling Window = 504)

### Key Metrics
- **Developed markets avg total spillover (504)**: 22.61%
- **Emerging markets avg total spillover (504)**: 14.92%

### Comparison 252 vs 504 Window
```
    Country     Group  MeanTS_252  MeanTS_504     Delta
     France Developed   28.081792   28.680231  0.598439
Netherlands Developed   28.112297   28.609159  0.496862
    Germany Developed   27.546548   28.187200  0.640652
     Sweden Developed   26.738433   26.622388 -0.116045
        USA Developed   26.212544   25.855432 -0.357112
      Italy Developed   25.586750   25.754191  0.167441
Switzerland Developed   25.740655   25.751131  0.010476
    Belgium Developed   24.937913   25.720703  0.782789
      Spain Developed   24.996231   25.392877  0.396646
    Ireland Developed   23.062837   23.604361  0.541524
```

---

## Replication Notes
| Issue | Resolution |
|-------|------------|
| Paper reports 1054 obs | Inconsistency documented; actual count used |
| '1 year' = 252 weekly obs | Numerical value 252 used |
| '2 years' = 504 weekly obs | Numerical value 504 used |
| Data source | Yahoo Finance (deviation from Refinitiv Eikon/LSEG) |
| Lag search range | BIC over lags 1–4 per window |
| Country subset for Exp 2 | Top-5 per group by |correlation| with VIX |
| K_max for cross-quantilogram | 12 weekly lags |
