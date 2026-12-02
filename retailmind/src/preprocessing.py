"""Prétraitement des transactions (chapitre 2 : étape « Prétraitement » du KDD).

Chaque étape est tracée dans un journal (nombre de lignes avant/après) pour
produire le tableau récapitulatif du README.
"""
import pandas as pd

from src.config import NON_PRODUCT_CODES


class CleaningLog:
    """Garde la trace du nombre de lignes à chaque étape du nettoyage."""

    def __init__(self):
        self.rows = []

    def record(self, step: str, before: int, after: int):
        self.rows.append(
            {"Étape": step, "Avant": before, "Après": after, "Supprimées": before - after}
        )

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Nombre et pourcentage de valeurs manquantes par colonne."""
    n_missing = df.isna().sum()
    return pd.DataFrame(
        {"Manquantes": n_missing, "%": (100 * n_missing / len(df)).round(2)}
    ).sort_values("Manquantes", ascending=False)


def split_returns(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sépare les annulations/retours (facture « C » ou quantité négative) des ventes."""
    is_return = df["Invoice"].str.startswith("C", na=False) | (df["Quantity"] < 0)
    return df[~is_return].copy(), df[is_return].copy()


def iqr_bounds(series: pd.Series, k: float = 1.5) -> tuple[float, float]:
    """Bornes de Tukey : [Q1 - k*IQR, Q3 + k*IQR]."""
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def winsorize(series: pd.Series, upper_q: float = 0.99) -> pd.Series:
    """Écrête les valeurs au-delà du quantile upper_q (traitement des valeurs extrêmes)."""
    return series.clip(upper=series.quantile(upper_q))


def clean_transactions(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, CleaningLog]:
    """Pipeline complet de nettoyage.

    Retourne (ventes_nettoyées, retours, journal).
    Les lignes sans Customer ID sont CONSERVÉES ici : elles restent utiles pour
    les règles d'association (le panier existe). On les retire seulement lors
    de l'agrégation par client (voir features.py).
    """
    log = CleaningLog()
    df = df.copy()

    n = len(df)
    df = df.drop_duplicates()
    log.record("Suppression des doublons", n, len(df))

    n = len(df)
    sales, returns = split_returns(df)
    log.record("Séparation des retours / annulations", n, len(sales))

    n = len(sales)
    sales = sales[sales["Price"] > 0]
    log.record("Prix <= 0", n, len(sales))

    n = len(sales)
    code = sales["StockCode"].str.upper().str.strip()
    sales = sales[~code.isin(NON_PRODUCT_CODES)]
    log.record("Codes non-produits (frais de port, ajustements...)", n, len(sales))

    n = len(sales)
    sales = sales.dropna(subset=["Description"])
    log.record("Description manquante", n, len(sales))

    # Transformation : nouvelles variables
    sales["Description"] = sales["Description"].str.strip().str.upper()
    sales["Amount"] = sales["Quantity"] * sales["Price"]
    sales["Year"] = sales["InvoiceDate"].dt.year
    sales["Month"] = sales["InvoiceDate"].dt.month
    sales["DayOfWeek"] = sales["InvoiceDate"].dt.dayofweek
    sales["Hour"] = sales["InvoiceDate"].dt.hour

    returns["Amount"] = returns["Quantity"].abs() * returns["Price"]

    return sales.reset_index(drop=True), returns.reset_index(drop=True), log
