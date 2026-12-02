"""Outils de clustering (chapitre 4).

- prepare_matrix   : log + standardisation des variables client
- diana            : classification hiérarchique DESCENDANTE (DIANA), codée à la main
                     car absente de scikit-learn / scipy
- evaluate         : indices de qualité (silhouette, Davies-Bouldin, Calinski-Harabasz)
- name_segments    : nomme les clusters selon leur profil RFM
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_STATE

CLUSTER_FEATURES = ["Recency", "Frequency", "Monetary", "AvgBasket", "NbProducts", "Tenure"]


def prepare_matrix(customers: pd.DataFrame, features=CLUSTER_FEATURES):
    """Transformation log1p (réduit l'asymétrie) puis centrage-réduction."""
    X = np.log1p(customers[features].clip(lower=0).to_numpy(dtype=float))
    scaler = StandardScaler()
    return scaler.fit_transform(X), scaler


# ---------------------------------------------------------------------------
# DIANA : DIvisive ANAlysis (Kaufman & Rousseeuw)
# ---------------------------------------------------------------------------
def _split_cluster(D: np.ndarray, members: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Divise un cluster en deux selon la procédure du « groupe dissident »."""
    sub = D[np.ix_(members, members)]
    n = len(members)
    # 1) l'objet le plus éloigné en moyenne des autres initie le groupe dissident
    avg = sub.sum(axis=1) / (n - 1)
    splinter = np.zeros(n, dtype=bool)
    splinter[np.argmax(avg)] = True

    # 2) on déplace un à un les objets plus proches du groupe dissident que du reste
    while True:
        rest = ~splinter
        n_rest = rest.sum()
        if n_rest <= 1:
            break
        # distance moyenne au reste (sans compter l'objet lui-même : D[i, i] = 0)
        d_rest = sub[:, rest].sum(axis=1) / (n_rest - 1)
        d_splinter = sub[:, splinter].mean(axis=1)
        diff = np.where(rest, d_rest - d_splinter, -np.inf)
        best = np.argmax(diff)
        if diff[best] <= 0:
            break
        splinter[best] = True
    return members[splinter], members[~splinter]


def diana(X: np.ndarray, n_clusters: int) -> np.ndarray:
    """Classification descendante : on part d'un seul groupe et on divise
    à chaque étape le cluster de plus grand diamètre, jusqu'à n_clusters.

    Complexité O(n²) en mémoire : à utiliser sur un échantillon (<= 2000 points).
    """
    diff = X[:, None, :] - X[None, :, :]
    D = np.sqrt((diff ** 2).sum(axis=2))

    clusters = [np.arange(len(X))]
    while len(clusters) < n_clusters:
        diameters = [D[np.ix_(c, c)].max() if len(c) > 1 else 0 for c in clusters]
        idx = int(np.argmax(diameters))
        a, b = _split_cluster(D, clusters.pop(idx))
        clusters += [a, b]

    labels = np.empty(len(X), dtype=int)
    for k, members in enumerate(clusters):
        labels[members] = k
    return labels


# ---------------------------------------------------------------------------
# Évaluation et interprétation
# ---------------------------------------------------------------------------
def evaluate(X: np.ndarray, labels: np.ndarray, sample_size: int = 3000) -> dict:
    """Indices internes de qualité. Silhouette calculée sur un échantillon (coût O(n²))."""
    return {
        "Silhouette (↑)": silhouette_score(
            X, labels, sample_size=min(sample_size, len(X)), random_state=RANDOM_STATE
        ),
        "Davies-Bouldin (↓)": davies_bouldin_score(X, labels),
        "Calinski-Harabasz (↑)": calinski_harabasz_score(X, labels),
    }


def name_segments(customers: pd.DataFrame, labels: np.ndarray) -> pd.Series:
    """Nomme chaque cluster d'après son profil RFM médian, comparé à la médiane
    de l'ensemble des clients :

                          fréquence élevée   fréquence faible
        achat récent      Champions          Nouveaux
        achat ancien      À risque           Perdus

    Si deux clusters tombent dans la même case, on les distingue par leur montant
    (« Champions (+) » = celui qui dépense le plus).
    """
    df = customers[["Recency", "Frequency", "Monetary"]].copy()
    df["cluster"] = labels
    prof = df.groupby("cluster").median()
    ref = customers[["Recency", "Frequency"]].median()

    def base_name(p):
        recent = p["Recency"] <= ref["Recency"]
        frequent = p["Frequency"] >= ref["Frequency"]
        return {(True, True): "Champions", (True, False): "Nouveaux",
                (False, True): "À risque", (False, False): "Perdus"}[(recent, frequent)]

    prof["name"] = prof.apply(base_name, axis=1)
    mapping = {}
    for name, grp in prof.groupby("name"):
        ordered = grp.sort_values("Monetary", ascending=False).index
        for rank, cluster in enumerate(ordered):
            mapping[cluster] = name if len(ordered) == 1 else f"{name} ({'+' * (len(ordered) - rank)})"
    return pd.Series(labels, index=customers.index).map(mapping)
