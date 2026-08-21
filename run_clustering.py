"""
Cluster analysis: k-means and hierarchical (Ward) clustering of countries
based on standardised cultural profiles (institutional trust, individualism,
future orientation, plus LTO for context).
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage, dendrogram
import json

main = pd.read_csv('data/main_n26.csv')

cluster_vars = ['trust_inst', 'hof_idv', 'future_orient', 'hof_lto']
X = main[cluster_vars].values
scaler = StandardScaler()
Xz = scaler.fit_transform(X)

# --- Determine optimal k: elbow (inertia) + silhouette, k = 2..6 ---
results = []
for k in range(2, 7):
    km = KMeans(n_clusters=k, n_init=25, random_state=42)
    labels = km.fit_predict(Xz)
    sil = silhouette_score(Xz, labels)
    results.append({'k': k, 'inertia': km.inertia_, 'silhouette': sil})
    print(f"k={k}: inertia={km.inertia_:.2f}, silhouette={sil:.3f}")

elbow_df = pd.DataFrame(results)
elbow_df.to_csv('tables/table7_cluster_k_selection.csv', index=False)

best_k = int(elbow_df.loc[elbow_df['silhouette'].idxmax(), 'k'])
print(f"\nBest k by silhouette: {best_k}")

# --- Final k-means solution ---
km_final = KMeans(n_clusters=best_k, n_init=25, random_state=42)
main['cluster_kmeans'] = km_final.fit_predict(Xz)
sil_final = silhouette_score(Xz, main['cluster_kmeans'])
print(f"Final k-means silhouette (k={best_k}): {sil_final:.3f}")

# --- Hierarchical (Ward) for comparison / dendrogram ---
Z = linkage(Xz, method='ward')
agg = AgglomerativeClustering(n_clusters=best_k, linkage='ward')
main['cluster_hier'] = agg.fit_predict(Xz)
sil_hier = silhouette_score(Xz, main['cluster_hier'])
print(f"Hierarchical (Ward) silhouette (k={best_k}): {sil_hier:.3f}")

# Agreement between the two methods (Adjusted Rand Index)
from sklearn.metrics import adjusted_rand_score
ari = adjusted_rand_score(main['cluster_kmeans'], main['cluster_hier'])
print(f"Adjusted Rand Index (k-means vs hierarchical agreement): {ari:.3f}")

# --- Cluster profiles ---
profile = main.groupby('cluster_kmeans')[cluster_vars + ['tea_rate', 'gdp_percap']].mean()
profile['n_countries'] = main.groupby('cluster_kmeans').size()
profile.to_csv('tables/table8_cluster_profiles.csv')
print("\n=== CLUSTER PROFILES (k-means) ===")
print(profile.round(2))

# List of countries per cluster
for c in sorted(main['cluster_kmeans'].unique()):
    countries = main.loc[main['cluster_kmeans']==c, 'country'].tolist()
    print(f"\nCluster {c} (n={len(countries)}): {', '.join(countries)}")

main[['iso3','country','trust_inst','hof_idv','future_orient','hof_lto','tea_rate','gdp_percap','cluster_kmeans','cluster_hier']].to_csv('tables/table9_country_cluster_assignments.csv', index=False)

with open('tables/cluster_summary.json','w') as f:
    json.dump({
        'best_k': best_k,
        'silhouette_kmeans': float(sil_final),
        'silhouette_hier': float(sil_hier),
        'ari': float(ari),
        'cluster_vars': cluster_vars
    }, f, indent=2)

# save linkage matrix and scaled data for figure generation
np.save('tables/Xz.npy', Xz)
main.to_csv('tables/main_with_clusters.csv', index=False)
print("\nSaved cluster tables to tables/")
