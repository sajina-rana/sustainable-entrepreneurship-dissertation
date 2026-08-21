"""
Generate all figures for the dissertation (Chapter 4) using matplotlib,
following the validated palette (blue/orange/aqua/yellow categorical;
blue sequential; blue<->red diverging).
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.decomposition import PCA

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'axes.edgecolor': '#c3c2b7',
    'axes.labelcolor': '#0b0b0b',
    'xtick.color': '#52514e',
    'ytick.color': '#52514e',
    'text.color': '#0b0b0b',
    'axes.grid': False,
    'figure.facecolor': '#fcfcfb',
    'axes.facecolor': '#fcfcfb',
    'savefig.facecolor': '#fcfcfb',
})

CAT = {
    'blue': '#2a78d6', 'orange': '#eb6834', 'aqua': '#1baf7a', 'yellow': '#eda100',
    'magenta': '#e87ba4', 'green': '#008300', 'violet': '#4a3aa7', 'red': '#e34948'
}
CAT_ORDER = [CAT['blue'], CAT['orange'], CAT['aqua'], CAT['yellow']]
MUTED = '#898781'
GRID = '#e1e0d9'
SEQ_BLUE = ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#2a78d6', '#1c5cab', '#104281']

def style_axes(ax):
    for spine in ['top','right']:
        ax.spines[spine].set_visible(False)
    ax.spines['left'].set_color('#c3c2b7')
    ax.spines['bottom'].set_color('#c3c2b7')
    ax.tick_params(colors='#52514e')

# ============================================================
# FIGURE 1: Correlation heatmap (diverging blue<->red)
# ============================================================
corr = pd.read_csv('tables/table2_correlations.csv', index_col=0)
labels_map = {
    'tea_rate':'TEA rate','trust_inst':'Institutional trust','hof_idv':'Individualism (Hofstede)',
    'future_orient':'Future orientation','hof_lto':'Long-term orientation (Hofstede)',
    'gdp_percap':'GDP per capita','reg_quality':'Regulatory quality'
}
corr = corr.rename(index=labels_map, columns=labels_map)

fig, ax = plt.subplots(figsize=(7.5, 6.2))
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list('divbluered', ['#0d366b', '#6da7ec', '#f0efec', '#ec9a99', '#e34948'])
im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
ax.set_xticks(range(len(corr.columns))); ax.set_xticklabels(corr.columns, rotation=40, ha='right', fontsize=9)
ax.set_yticks(range(len(corr.index))); ax.set_yticklabels(corr.index, fontsize=9)
for i in range(len(corr.index)):
    for j in range(len(corr.columns)):
        v = corr.values[i,j]
        txt_color = '#ffffff' if abs(v) > 0.55 else '#0b0b0b'
        ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=8, color=txt_color)
ax.set_xticks(np.arange(-.5, len(corr.columns), 1), minor=True)
ax.set_yticks(np.arange(-.5, len(corr.index), 1), minor=True)
ax.grid(which='minor', color='#fcfcfb', linewidth=2)
ax.tick_params(which='minor', bottom=False, left=False)
for spine in ax.spines.values():
    spine.set_visible(False)
cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.ax.tick_params(labelsize=8, colors='#52514e')
cbar.outline.set_visible(False)
ax.set_title('Figure 4.1  Pearson correlation matrix (N=26 countries)', fontsize=10.5, loc='left', pad=12)
plt.tight_layout()
plt.savefig('figures/fig1_correlation_heatmap.png', dpi=200)
plt.close()

# ============================================================
# FIGURE 2: Regression coefficient plot (M5, standardized, with 95% CI)
# ============================================================
reg = pd.read_csv('tables/table3_regression_coeffs.csv')
m5 = reg[reg['model']=='M5_controls'].copy()
m5 = m5[m5['term']!='Intercept']
term_labels = {
    'trust_inst_z':'Institutional trust','hof_idv_z':'Individualism (Hofstede)',
    'future_orient_z':'Future orientation','gdp_percap_z':'GDP per capita','reg_quality_z':'Regulatory quality'
}
m5['label'] = m5['term'].map(term_labels)
m5['ci_lo'] = m5['coef'] - 1.96*m5['se']
m5['ci_hi'] = m5['coef'] + 1.96*m5['se']
m5 = m5.sort_values('coef')

fig, ax = plt.subplots(figsize=(7.5, 4))
y = np.arange(len(m5))
colors = [CAT['red'] if p < 0.05 else MUTED for p in m5['p']]
ax.hlines(y, m5['ci_lo'], m5['ci_hi'], color=colors, linewidth=2, zorder=2)
ax.scatter(m5['coef'], y, color=colors, s=55, zorder=3, edgecolor='white', linewidth=0.8)
ax.axvline(0, color='#c3c2b7', linewidth=1, linestyle='--', zorder=1)
ax.set_yticks(y); ax.set_yticklabels(m5['label'], fontsize=10)
ax.set_xlabel('Standardised coefficient on TEA rate (95% CI, HC3 robust SE)', fontsize=9.5, color='#52514e')
style_axes(ax)
ax.set_title('Figure 4.2  Standardised regression coefficients — full model (N=26)', fontsize=10.5, loc='left', pad=12)
plt.tight_layout()
plt.savefig('figures/fig2_regression_coefficients.png', dpi=200)
plt.close()

# ============================================================
# FIGURE 3: Elbow + silhouette (k selection)
# ============================================================
ksel = pd.read_csv('tables/table7_cluster_k_selection.csv')
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
ax1, ax2 = axes
ax1.plot(ksel['k'], ksel['inertia'], color=CAT['blue'], marker='o', markersize=5, linewidth=2)
ax1.set_xlabel('Number of clusters (k)', fontsize=9.5, color='#52514e')
ax1.set_ylabel('Within-cluster inertia', fontsize=9.5, color='#52514e')
ax1.set_title('Elbow method', fontsize=10, loc='left')
style_axes(ax1)

ax2.plot(ksel['k'], ksel['silhouette'], color=CAT['orange'], marker='o', markersize=5, linewidth=2)
ax2.axhline(0.40, color='#c3c2b7', linewidth=1, linestyle='--')
ax2.text(ksel['k'].max(), 0.40, ' target 0.40', fontsize=8, color=MUTED, va='bottom', ha='right')
ax2.set_xlabel('Number of clusters (k)', fontsize=9.5, color='#52514e')
ax2.set_ylabel('Silhouette score', fontsize=9.5, color='#52514e')
ax2.set_title('Silhouette score', fontsize=10, loc='left')
style_axes(ax2)
fig.suptitle('Figure 4.3  Cluster count selection (k-means, N=26)', fontsize=10.5, x=0.02, ha='left', y=1.02)
plt.tight_layout()
plt.savefig('figures/fig3_elbow_silhouette.png', dpi=200)
plt.close()

# ============================================================
# FIGURE 4: Dendrogram (hierarchical, Ward)
# ============================================================
Xz = np.load('tables/Xz.npy')
main_c = pd.read_csv('tables/main_with_clusters.csv')
Z = linkage(Xz, method='ward')
fig, ax = plt.subplots(figsize=(9.5, 5.5))
dendrogram(Z, labels=main_c['country'].values, ax=ax, color_threshold=0,
           above_threshold_color=MUTED, leaf_font_size=8.5)
for spine in ['top','right','left']:
    ax.spines[spine].set_visible(False)
ax.spines['bottom'].set_color('#c3c2b7')
ax.set_ylabel('Ward linkage distance', fontsize=9.5, color='#52514e')
ax.tick_params(axis='x', rotation=75, colors='#52514e')
ax.tick_params(axis='y', colors='#52514e')
ax.set_title('Figure 4.4  Hierarchical clustering dendrogram (Ward linkage, N=26)', fontsize=10.5, loc='left', pad=12)
plt.tight_layout()
plt.savefig('figures/fig4_dendrogram.png', dpi=200)
plt.close()

# ============================================================
# FIGURE 5: Cluster scatter (PCA 2D projection)
# ============================================================
pca = PCA(n_components=2)
pcs = pca.fit_transform(Xz)
main_c['pc1'] = pcs[:,0]
main_c['pc2'] = pcs[:,1]
var_exp = pca.explained_variance_ratio_

fig, ax = plt.subplots(figsize=(8, 6.2))
cluster_names = {0:'Cluster A', 1:'Cluster B', 2:'Cluster C', 3:'Cluster D'}
for c in sorted(main_c['cluster_kmeans'].unique()):
    sub = main_c[main_c['cluster_kmeans']==c]
    ax.scatter(sub['pc1'], sub['pc2'], color=CAT_ORDER[c % 4], s=70, alpha=0.9,
               edgecolor='white', linewidth=0.7, label=f'{cluster_names[c]} (n={len(sub)})', zorder=3)
    for _, row in sub.iterrows():
        ax.annotate(row['iso3'], (row['pc1'], row['pc2']), fontsize=7.2, color='#52514e',
                    xytext=(4,3), textcoords='offset points')
ax.axhline(0, color=GRID, linewidth=1, zorder=1)
ax.axvline(0, color=GRID, linewidth=1, zorder=1)
ax.set_xlabel(f'PC1 ({var_exp[0]*100:.0f}% variance)', fontsize=9.5, color='#52514e')
ax.set_ylabel(f'PC2 ({var_exp[1]*100:.0f}% variance)', fontsize=9.5, color='#52514e')
style_axes(ax)
ax.legend(frameon=False, fontsize=9, loc='best')
ax.set_title('Figure 4.5  Country cultural clusters — PCA projection (k-means, k=4)', fontsize=10.5, loc='left', pad=12)
plt.tight_layout()
plt.savefig('figures/fig5_cluster_scatter.png', dpi=200)
plt.close()

# ============================================================
# FIGURE 6: Cluster profile bar chart (grouped, standardised means)
# ============================================================
prof_vars = ['trust_inst','hof_idv','future_orient','hof_lto']
prof_labels = ['Institutional\ntrust','Individualism','Future\norientation','Long-term\norientation']
z = main_c.copy()
for v in prof_vars:
    z[v+'_z'] = (z[v]-z[v].mean())/z[v].std()
prof_z = z.groupby('cluster_kmeans')[[v+'_z' for v in prof_vars]].mean()

fig, ax = plt.subplots(figsize=(9, 4.5))
x = np.arange(len(prof_vars))
width = 0.19
for i, c in enumerate(sorted(prof_z.index)):
    vals = prof_z.loc[c].values
    ax.bar(x + (i-1.5)*width, vals, width, color=CAT_ORDER[c % 4], label=f'{cluster_names[c]}', zorder=3)
ax.axhline(0, color='#c3c2b7', linewidth=1)
ax.set_xticks(x); ax.set_xticklabels(prof_labels, fontsize=9.5)
ax.set_ylabel('Standardised mean (z-score)', fontsize=9.5, color='#52514e')
style_axes(ax)
ax.legend(frameon=False, fontsize=8.5, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.12))
ax.set_title('Figure 4.6  Cultural profile by cluster (standardised means)', fontsize=10.5, loc='left', pad=12)
plt.tight_layout()
plt.savefig('figures/fig6_cluster_profiles_bar.png', dpi=200)
plt.close()

# ============================================================
# FIGURE 7: TEA rate by cluster (boxplot/strip)
# ============================================================
fig, ax = plt.subplots(figsize=(7.5, 4.3))
data_by_cluster = [main_c[main_c['cluster_kmeans']==c]['tea_rate'].values for c in sorted(main_c['cluster_kmeans'].unique())]
bp = ax.boxplot(data_by_cluster, patch_artist=True, widths=0.5,
                 medianprops=dict(color='#0b0b0b', linewidth=1.5),
                 whiskerprops=dict(color='#898781'), capprops=dict(color='#898781'),
                 flierprops=dict(marker='o', markerfacecolor='none', markeredgecolor='#898781', markersize=5))
for patch, c in zip(bp['boxes'], sorted(main_c['cluster_kmeans'].unique())):
    patch.set_facecolor(CAT_ORDER[c % 4])
    patch.set_alpha(0.55)
    patch.set_edgecolor(CAT_ORDER[c % 4])
for i, c in enumerate(sorted(main_c['cluster_kmeans'].unique())):
    sub = main_c[main_c['cluster_kmeans']==c]
    jitter = np.random.default_rng(1).uniform(-0.08, 0.08, len(sub))
    ax.scatter(np.full(len(sub), i+1)+jitter, sub['tea_rate'], color=CAT_ORDER[c % 4], s=28, zorder=3, edgecolor='white', linewidth=0.5)
ax.set_xticklabels([cluster_names[c] for c in sorted(main_c['cluster_kmeans'].unique())], fontsize=9.5)
ax.set_ylabel('TEA rate (%)', fontsize=9.5, color='#52514e')
style_axes(ax)
ax.set_title('Figure 4.7  Total early-stage entrepreneurial activity (TEA) rate by cultural cluster', fontsize=10.5, loc='left', pad=12)
plt.tight_layout()
plt.savefig('figures/fig7_tea_by_cluster.png', dpi=200)
plt.close()

print("All matplotlib figures saved to figures/")
print(main_c[['iso3','country','cluster_kmeans']].to_string())
