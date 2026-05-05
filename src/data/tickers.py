"""
Country-to-ticker mapping for 40 global stock market indices.

Data source: Yahoo Finance (documented deviation from Refinitiv Eikon/LSEG).
Weekly closing prices are used directly from the vendor.
"""

VIX_TICKER = "^VIX"

# Developed market countries and their Yahoo Finance index tickers
DEVELOPED_MARKETS: dict[str, str] = {
    "Australia": "^AXJO",
    "Austria": "^ATX",
    "Belgium": "^BFX",
    "Canada": "^GSPTSE",
    "Denmark": "^OMXC25",
    "Finland": "^OMXH25",
    "France": "^FCHI",
    "Germany": "^GDAXI",
    "Ireland": "^ISEQ",
    "Italy": "FTSEMIB.MI",
    "Japan": "^N225",
    "Netherlands": "^AEX",
    "New Zealand": "^NZ50",
    "Portugal": "PSI20.LS",
    "Singapore": "^STI",
    "Spain": "^IBEX",
    "Sweden": "^OMX",
    "Switzerland": "^SSMI",
    "United Kingdom": "^FTSE",
    "USA": "^GSPC",
}

# Emerging market countries and their Yahoo Finance index tickers.
# Documented deviations from Refinitiv Eikon/LSEG:
#   Colombia (^COLCAP), Czechia (PX.PR), Egypt (^CASE30), Peru (^SPBLPGPT),
#   Poland (^WIG20) are unavailable on Yahoo Finance weekly; excluded.
#   Jordan (^AMMAN) and Turkiye (XU100.IS) have limited history; included.
EMERGING_MARKETS: dict[str, str] = {
    "Brazil": "^BVSP",
    "Argentina": "^MERV",
    "Chile": "^IPSA",
    "China": "000001.SS",
    "Hungary": "^BUX",
    "India": "^BSESN",
    "Indonesia": "^JKSE",
    "Jordan": "^AMMAN",
    "Malaysia": "^KLSE",
    "Mexico": "^MXX",
    "Philippines": "PSEi.PS",
    "South Africa": "^J203.JO",
    "South Korea": "^KS11",
    "Thailand": "^SET.BK",
    "Turkiye": "XU100.IS",
}

ALL_MARKETS: dict[str, str] = {**DEVELOPED_MARKETS, **EMERGING_MARKETS}

DEVELOPED_COUNTRIES: list[str] = list(DEVELOPED_MARKETS.keys())
EMERGING_COUNTRIES: list[str] = list(EMERGING_MARKETS.keys())
ALL_COUNTRIES: list[str] = DEVELOPED_COUNTRIES + EMERGING_COUNTRIES
