"""
clustering.py — Clustering functions
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score


def find_optimal_k(X, k_range=range(2, 11), scale=True, plot=True):
    """
    Uses two methods to recommend the best number of clusters K:

    Elbow (inertia): sum of squared distances to cluster centers.
    Plot inertia vs K — choose where the curve stops dropping fast.

    Silhouette: how similar each point is to its own cluster vs others.
    Range -1 to 1 — higher is better. Choose K with highest score.

    Rule of thumb: pick K where both methods agree.

    Returns best_k, X_scaled.
    """
    if scale:
        scaler = StandardScaler()
        X_sc   = scaler.fit_transform(X)
    else:
        X_sc = np.array(X)

    inertias, silhouettes = [], []

    for k in k_range:
        km     = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_sc)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_sc, labels))

    best_k = list(k_range)[np.argmax(silhouettes)]
    print(f'Best K by Silhouette: {best_k} (score={max(silhouettes):.3f})')

    if plot:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        axes[0].plot(list(k_range), inertias, 'o-', color='steelblue')
        axes[0].set_xlabel('K')
        axes[0].set_ylabel('Inertia')
        axes[0].set_title('Elbow Method — look for the bend')

        axes[1].plot(list(k_range), silhouettes, 'o-', color='tomato')
        axes[1].axvline(best_k, color='black', linestyle='--',
                        label=f'Best K={best_k}')
        axes[1].set_xlabel('K')
        axes[1].set_ylabel('Silhouette Score')
        axes[1].set_title('Silhouette — higher is better')
        axes[1].legend()

        plt.tight_layout()
        plt.show()

    return best_k, X_sc


def fit_and_profile_clusters(X, X_sc, k, feature_names=None, plot=True):
    """
    Fits KMeans with chosen K and profiles each cluster.

    Profile table: mean value of each feature per cluster.
    This is what you'd present to a ZS client:
    'Cluster 0 = high-volume oncologists in the Northeast,
     Cluster 1 = low-volume primary care in rural areas'

    Metrics:
    - Silhouette: higher = better separated clusters
    - Davies-Bouldin: lower = better separated clusters

    PCA 2D plot: dimensionality reduction for visualization only —
    not used for clustering itself.

    Returns labels array, profile DataFrame.
    """
    km     = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_sc)

    X_prof           = pd.DataFrame(X, columns=feature_names) if feature_names else pd.DataFrame(X)
    X_prof['cluster'] = labels

    profile = X_prof.groupby('cluster').mean().round(2)
    sizes   = X_prof['cluster'].value_counts().sort_index()

    print('CLUSTER SIZES:')
    for c, s in sizes.items():
        print(f'  Cluster {c}: {s} ({s/len(X_prof)*100:.1f}%)')

    print('\nCLUSTER PROFILES:')
    print(profile.to_string())
    print(f'\nSilhouette:     {silhouette_score(X_sc, labels):.3f}  (higher = better)')
    print(f'Davies-Bouldin: {davies_bouldin_score(X_sc, labels):.3f} (lower = better)')

    if plot:
        pca  = PCA(n_components=2, random_state=42)
        X_2d = pca.fit_transform(X_sc)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Scatter
        colors = plt.cm.Set2(np.linspace(0, 1, k))
        for i, color in zip(range(k), colors):
            mask = labels == i
            axes[0].scatter(X_2d[mask, 0], X_2d[mask, 1],
                            color=color, alpha=0.5, s=20, label=f'Cluster {i}')
        axes[0].set_title('Clusters — PCA 2D Projection')
        axes[0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)')
        axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)')
        axes[0].legend()

        # Radar chart
        features = profile.columns.tolist()
        n_feat   = len(features)
        angles   = np.linspace(0, 2 * np.pi, n_feat, endpoint=False).tolist()
        angles  += angles[:1]
        norm     = (profile - profile.min()) / (profile.max() - profile.min() + 1e-9)

        ax_radar = fig.add_subplot(122, polar=True)
        for i, (idx, row) in enumerate(norm.iterrows()):
            vals = row.tolist() + row.tolist()[:1]
            ax_radar.plot(angles, vals, lw=2, color=colors[i], label=f'Cluster {idx}')
            ax_radar.fill(angles, vals, alpha=0.1, color=colors[i])
        ax_radar.set_thetagrids(np.degrees(angles[:-1]), features)
        ax_radar.set_title('Cluster Profiles — Radar Chart', pad=20)
        ax_radar.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))

        # Remove the default axes[1] since we replaced it with polar
        fig.delaxes(axes[1])
        plt.tight_layout()
        plt.show()

    return labels, profile
