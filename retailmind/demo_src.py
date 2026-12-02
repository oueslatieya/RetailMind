"""Démonstration des 4 modules de src/ : chaque fonction est appelée et son résultat affiché.

Pratique pour la vidéo de présentation : on montre le code, puis on exécute la partie
correspondante dans le terminal.

Usage (depuis la racine du projet) :
    .venv\\Scripts\\python.exe demo_src.py            # tout
    .venv\\Scripts\\python.exe demo_src.py 1          # 1 = data_loader
    .venv\\Scripts\\python.exe demo_src.py 2          # 2 = preprocessing
    .venv\\Scripts\\python.exe demo_src.py 3          # 3 = features
    .venv\\Scripts\\python.exe demo_src.py 4          # 4 = clustering
"""
import sys
import time
import warnings

import numpy as np
import pandas as pd

from src.config import CUTOFF_DATE, PREDICTION_HORIZON_DAYS, RANDOM_STATE
from src.data_loader import load_raw
from src.preprocessing import clean_transactions, iqr_bounds, missing_report, split_returns, winsorize
from src.features import build_customer_features, build_regression_dataset, log_transform, rfm_scores
from src.clustering import CLUSTER_FEATURES, diana, evaluate, name_segments, prepare_matrix

warnings.filterwarnings("ignore")
pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)
pd.set_option("display.float_format", lambda v: f"{v:,.2f}")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def title(text):
    print("\n" + "=" * 78 + f"\n  {text}\n" + "=" * 78)


def sub(text):
    print(f"\n--- {text}")


# ---------------------------------------------------------------------------
def demo_data_loader():
    title("1. src/data_loader.py  —  load_raw()")
    t = time.perf_counter()
    raw = load_raw()
    sub(f"Lecture du Parquet en {time.perf_counter() - t:.2f} s")
    print(f"Dimensions : {raw.shape[0]:,} lignes x {raw.shape[1]} colonnes")
    print(f"Période    : {raw['InvoiceDate'].min():%d/%m/%Y} -> {raw['InvoiceDate'].max():%d/%m/%Y}")
    sub("Types des colonnes (Invoice/StockCode forcés en texte)")
    print(raw.dtypes.to_string())
    sub("3 premières lignes")
    print(raw.head(3).to_string())
    return raw


# ---------------------------------------------------------------------------
def demo_preprocessing(raw):
    title("2. src/preprocessing.py")

    sub("missing_report(raw) : valeurs manquantes par colonne")
    print(missing_report(raw).to_string())

    sub("split_returns(raw) : facture 'C' ou quantité < 0  ->  retour")
    ventes, retours = split_returns(raw)
    print(f"Ventes : {len(ventes):,} | Retours : {len(retours):,}")
    print(retours[["Invoice", "StockCode", "Quantity", "Price"]].head(3).to_string())

    sub("clean_transactions(raw) : pipeline complet + journal")
    t = time.perf_counter()
    sales, returns, log = clean_transactions(raw)
    print(log.to_frame().to_string(index=False))
    print(f"(exécuté en {time.perf_counter() - t:.1f} s)")

    sub("Nouvelles variables créées (Amount = Quantity x Price, Year, Month, ...)")
    print(sales[["Quantity", "Price", "Amount", "Year", "Month", "DayOfWeek", "Hour"]].head(3).to_string())

    sub("iqr_bounds(sales['Amount']) : bornes de Tukey [Q1 - 1.5 IQR ; Q3 + 1.5 IQR]")
    low, high = iqr_bounds(sales["Amount"])
    n_out = (sales["Amount"] > high).sum()
    print(f"Bornes : [{low:.2f} ; {high:.2f}] £  ->  {n_out:,} lignes au-dessus "
          f"({100 * n_out / len(sales):.1f} %)  => on ne les supprime pas")

    sub("winsorize(sales['Amount'], 0.99) : écrêtage au 99e centile")
    w = winsorize(sales["Amount"])
    print(f"Max avant : {sales['Amount'].max():,.2f} £  |  max après : {w.max():,.2f} £")
    return sales, returns


# ---------------------------------------------------------------------------
def demo_features(sales, returns):
    title("3. src/features.py")

    sub("build_customer_features(sales, returns) : 1 ligne = 1 client")
    customers = build_customer_features(sales, returns)
    print(f"{len(customers):,} clients")
    print(customers.head(5).to_string())

    sub("Statistiques descriptives (asymétrie : moyenne >> médiane)")
    print(customers[CLUSTER_FEATURES].describe().loc[["mean", "50%", "max"]].to_string())

    sub("rfm_scores(customers) : discrétisation en quintiles (1 à 5)")
    rfm = rfm_scores(customers)
    print(rfm[["Recency", "Frequency", "Monetary", "R_score", "F_score", "M_score", "RFM_score"]]
          .head(5).to_string())

    sub("log_transform(...) : coefficient d'asymétrie (skewness) avant / après")
    cols = ["Recency", "Frequency", "Monetary"]
    logged = log_transform(customers, cols)
    print(pd.DataFrame({"Avant": customers[cols].skew(), "Après log": logged[cols].skew()}).to_string())

    sub(f"build_regression_dataset(cutoff={CUTOFF_DATE}, horizon={PREDICTION_HORIZON_DAYS} j)")
    reg = build_regression_dataset(sales, returns, CUTOFF_DATE, PREDICTION_HORIZON_DAYS)
    print(f"{len(reg):,} clients actifs avant la coupure | taux de churn : {100 * reg['Churn'].mean():.1f} %")
    print(reg[["Recency", "Frequency", "Monetary", "FutureSpend", "Churn"]].head(5).to_string())
    return customers


# ---------------------------------------------------------------------------
def demo_clustering(customers):
    title("4. src/clustering.py")

    sub("prepare_matrix(customers) : log1p + StandardScaler")
    X, scaler = prepare_matrix(customers)
    print(f"Matrice : {X.shape}  |  moyennes ≈ {X.mean(axis=0).round(2)}  |  écarts-types ≈ {X.std(axis=0).round(2)}")

    sub("diana(X_echantillon, 3) : classification descendante codée à la main")
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(X), size=1500, replace=False)
    t = time.perf_counter()
    labels_d = diana(X[idx], 3)
    print(f"1 500 clients divisés en 3 groupes en {time.perf_counter() - t:.1f} s")
    print("Taille des groupes :", np.bincount(labels_d).tolist())

    sub("evaluate(X, labels) : indices de qualité de DIANA")
    for k, v in evaluate(X[idx], labels_d).items():
        print(f"  {k:24s} {v:8.3f}")

    sub("evaluate(...) pour K-means (k=3) sur tous les clients, pour comparer")
    from sklearn.cluster import KMeans
    labels_k = KMeans(3, n_init=10, random_state=RANDOM_STATE).fit_predict(X)
    for k, v in evaluate(X, labels_k).items():
        print(f"  {k:24s} {v:8.3f}")

    sub("name_segments(customers, labels) : grille RFM -> noms métier")
    names = name_segments(customers, labels_k)
    prof = customers.assign(Segment=names).groupby("Segment").agg(
        Clients=("Recency", "size"), Recence_med=("Recency", "median"),
        Frequence_med=("Frequency", "median"), CA=("Monetary", "sum"))
    prof["% clients"] = 100 * prof["Clients"] / prof["Clients"].sum()
    prof["% CA"] = 100 * prof["CA"] / prof["CA"].sum()
    print(prof.drop(columns="CA").to_string())
    print(f"\nMédianes de référence : récence {customers['Recency'].median():.0f} j, "
          f"fréquence {customers['Frequency'].median():.0f} commandes")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    raw = demo_data_loader() if part in ("1", "all") else load_raw()
    if part == "1":
        sys.exit()
    sales, returns = demo_preprocessing(raw) if part in ("2", "all") else clean_transactions(raw)[:2]
    if part == "2":
        sys.exit()
    if part in ("3", "all"):
        customers = demo_features(sales, returns)
    else:
        customers = build_customer_features(sales, returns)
    if part in ("4", "all"):
        demo_clustering(customers)
