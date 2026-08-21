# Cultural Drivers of Sustainable Entrepreneurship — Analysis Code

MSc Business Analytics dissertation, University of Greenwich (Jainil Jain, 2026).

This repository contains the analysis code referenced in Chapter 6 of the dissertation
*"Cultural Drivers of Sustainable Entrepreneurship: A Global Analysis"*. It regenerates every
table and figure in Chapter 4 from the supervisor-approved dataset.

## Contents

- `data/` — CSV extracts of the supervisor-approved dataset (`main_n26.csv`, `robustness_n21.csv`, `full_n66.csv`).
- `run_analysis.py` — descriptive statistics, correlation matrix, OLS regression models (HC3 robust SE), VIF diagnostics, and the robustness-check regression. Outputs to `tables/`.
- `run_clustering.py` — k-means and Ward hierarchical clustering, elbow/silhouette selection, cluster profiles. Outputs to `tables/`.
- `make_figures.py` — all Chapter 4 figures (correlation heatmap, regression coefficient plot, elbow/silhouette, dendrogram, PCA cluster scatter, cluster profile bars, TEA-by-cluster boxplot, cluster/region chart). Outputs to `figures/`.
- `build_dataset.py` — **not included here**; this is the original data-cleaning pipeline that merged WVS, Hofstede, World Bank, and GEM sources into the analysis-ready workbook. Add it to this repository alongside the scripts above once you have the file, so the full pipeline (raw sources → analysis-ready data → results) is reproducible end to end.

## Requirements

Python 3.11+, with: `pandas`, `numpy`, `statsmodels`, `scikit-learn`, `scipy`, `matplotlib`.

```bash
pip install pandas numpy statsmodels scikit-learn scipy matplotlib
```

## Running

```bash
python run_analysis.py      # descriptives, correlations, regression, VIF, robustness check
python run_clustering.py    # k-means + hierarchical clustering, cluster profiles
python make_figures.py      # all Chapter 4 figures
```

## Data provenance

All data are derived from anonymised, publicly available secondary sources: World Values Survey
Wave 7, Hofstede Insights' cultural dimension scores, World Bank World Development Indicators and
Worldwide Governance Indicators, and Global Entrepreneurship Monitor national-level data. See
Chapter 3 (Methodology and Data) and Appendix A (Variable Dictionary) of the dissertation for full
source details and construction methods.
