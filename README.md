# Inquiro Example Notebooks

Interactive statistical analysis notebooks built with [Marimo](https://marimo.io) and exportable as standalone WASM applications.

## Notebooks

1. **Female Labor Force Participation & Economic Growth** (`flfp_economic_growth_analysis.py`)
   - Panel data analysis of FLFP and GDP using World Bank WDI data
   - Cross-sectional regression with HC3 robust standard errors
   - Comprehensive diagnostics (heteroskedasticity, multicollinearity, influence)

2. **Electricity Access & Poverty Reduction** (`electricity_poverty_analysis.py`)
   - Fixed effects panel regression
   - Policy implications for SDG7

3. **Gender Productivity Gap in Nigerian Agriculture** (`gender_productivity_nigeria.py`)
   - Plot-level analysis with cluster-robust standard errors
   - Heterogeneity analysis by wealth quintile

## Data Sources

- World Bank World Development Indicators (WDI)
- Nigeria General Household Survey Panel (Wave 4)

## Running Locally

```bash
pip install marimo
marimo run notebooks/flfp_economic_growth_analysis.py
```

## License

MIT
