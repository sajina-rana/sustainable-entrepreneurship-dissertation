"""
Cultural Drivers of Sustainable Entrepreneurship — Statistical Analysis
MSc Business Analytics Dissertation, University of Greenwich

Runs on the supervisor-approved analysis-ready dataset:
  - Main Dataset (N=26): country-level regression, primary DV = tea_rate
  - Robustness Subsample (N=21): robustness-check regression, DV = sustainable_entr_rate

NOTE ON MODEL TYPE: the analysis-ready workbook supplied for this stage contains
one row per country (aggregated country-level means), not individual WVS respondent
records. A true multi-level model (individuals nested within countries, with an
Intraclass Correlation Coefficient) requires Level-1 (individual) rows, which are not
present in this file. The analysis below therefore fits a country-level (Level-2 only)
multiple regression, which is what the available data structure actually supports.
This deviation from the original proposal is treated as a methodological adaptation
and reported transparently in Chapter 3.
"""
import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
import json

pd.set_option('display.width', 140)
pd.set_option('display.max_columns', 30)

main = pd.read_csv('data/main_n26.csv')
rob = pd.read_csv('data/robustness_n21.csv')

results = {}

# ---------------------------------------------------------------
# 1. DESCRIPTIVE STATISTICS
# ---------------------------------------------------------------
desc_vars = ['trust_general','trust_group','trust_inst','future_orient',
             'hof_idv','hof_lto','gdp_percap','reg_quality','tea_rate']
desc = main[desc_vars].describe().T[['count','mean','std','min','50%','max']]
desc.columns = ['N','Mean','SD','Min','Median','Max']
desc.to_csv('tables/table1_descriptives.csv')
print("=== DESCRIPTIVES (Main, N=26) ===")
print(desc.round(2))

# ---------------------------------------------------------------
# 2. CORRELATION MATRIX
# ---------------------------------------------------------------
corr_vars = ['tea_rate','trust_inst','hof_idv','future_orient','hof_lto','gdp_percap','reg_quality']
corr = main[corr_vars].corr(method='pearson')
corr.to_csv('tables/table2_correlations.csv')
print("\n=== CORRELATION MATRIX ===")
print(corr.round(2))

# ---------------------------------------------------------------
# 3. REGRESSION MODELS (Main dataset, N=26, DV = tea_rate)
# Focal predictors: trust_inst (institutional trust), hof_idv (individualism),
# future_orient (future orientation). Controls: gdp_percap, reg_quality.
# Standardise predictors for comparability of coefficients given small N.
# ---------------------------------------------------------------
m = main.copy()
std_vars = ['trust_inst','hof_idv','future_orient','hof_lto','gdp_percap','reg_quality']
for v in std_vars:
    m[v+'_z'] = (m[v]-m[v].mean())/m[v].std()

model_specs = {
    'M1_trust':      'tea_rate ~ trust_inst_z',
    'M2_individualism': 'tea_rate ~ hof_idv_z',
    'M3_future':     'tea_rate ~ future_orient_z',
    'M4_full':       'tea_rate ~ trust_inst_z + hof_idv_z + future_orient_z',
    'M5_controls':   'tea_rate ~ trust_inst_z + hof_idv_z + future_orient_z + gdp_percap_z + reg_quality_z',
}

reg_summary_rows = []
fitted_models = {}
for name, formula in model_specs.items():
    fit = smf.ols(formula, data=m).fit(cov_type='HC3')  # robust SE given small-N heteroskedasticity risk
    fitted_models[name] = fit
    for var in fit.params.index:
        reg_summary_rows.append({
            'model': name, 'term': var,
            'coef': fit.params[var], 'se': fit.bse[var],
            'p': fit.pvalues[var], 't': fit.tvalues[var]
        })
    print(f"\n=== {name}: {formula} ===")
    print(fit.summary())

reg_df = pd.DataFrame(reg_summary_rows)
reg_df.to_csv('tables/table3_regression_coeffs.csv', index=False)

fit_stats = pd.DataFrame({
    name: {
        'N': int(fit.nobs),
        'R2': fit.rsquared,
        'Adj_R2': fit.rsquared_adj,
        'F': fit.fvalue,
        'F_pvalue': fit.f_pvalue
    } for name, fit in fitted_models.items()
}).T
fit_stats.to_csv('tables/table4_model_fit.csv')
print("\n=== MODEL FIT STATS ===")
print(fit_stats.round(3))

# VIF for full model (M5) predictors
X = sm.add_constant(m[['trust_inst_z','hof_idv_z','future_orient_z','gdp_percap_z','reg_quality_z']])
vif = pd.DataFrame({
    'variable': X.columns,
    'VIF': [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
})
vif.to_csv('tables/table5_vif.csv', index=False)
print("\n=== VIF (M5 predictors) ===")
print(vif.round(2))

# ---------------------------------------------------------------
# 4. ROBUSTNESS CHECK REGRESSION (N=21, DV = sustainable_entr_rate)
# ---------------------------------------------------------------
r = rob.copy()
for v in ['trust_inst','hof_idv','future_orient']:
    r[v+'_z'] = (r[v]-r[v].mean())/r[v].std()

rob_formula = 'sustainable_entr_rate ~ trust_inst_z + hof_idv_z + future_orient_z'
rob_fit = smf.ols(rob_formula, data=r).fit(cov_type='HC3')
print(f"\n=== ROBUSTNESS MODEL (N=21): {rob_formula} ===")
print(rob_fit.summary())

rob_rows = []
for var in rob_fit.params.index:
    rob_rows.append({'term': var, 'coef': rob_fit.params[var], 'se': rob_fit.bse[var],
                      'p': rob_fit.pvalues[var], 't': rob_fit.tvalues[var]})
pd.DataFrame(rob_rows).to_csv('tables/table6_robustness_regression.csv', index=False)

# Also correlate TEA rate with sustainability-specific rate for the N=21 overlap, as validity check
tea_vs_sdg_corr = r[['tea_rate','sustainable_entr_rate']].corr().iloc[0,1]
print(f"\nCorrelation TEA rate vs sustainability-specific rate (N=21): {tea_vs_sdg_corr:.3f}")

with open('tables/summary_stats.json','w') as f:
    json.dump({
        'tea_vs_sdg_corr': float(tea_vs_sdg_corr),
        'n_main': len(main),
        'n_robustness': len(rob),
        'n_full': 66,
    }, f, indent=2)

print("\nDone: descriptives, correlations, regressions, VIF, robustness check saved to tables/")
