"""Construction des variables client (RFM et autres) et découpage temporel.

- build_customer_features : table client utilisée pour le clustering (chapitre 4).
- build_regression_dataset : X avant la date de coupure, Y après (chapitre 3).
"""
import numpy as np
import pandas as pd


def build_customer_features(
    sales: pd.DataFrame,
    returns: pd.DataFrame | None = None,
    reference_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Agrège les transactions par client.

    Variables :
        Recency       : jours depuis le dernier achat (par rapport à reference_date)
        Frequency     : nombre de factures distinctes
        Monetary      : montant total dépensé
        AvgBasket     : panier moyen (Monetary / Frequency)
        NbProducts    : nombre de produits distincts achetés
        Tenure        : ancienneté en jours (premier achat -> reference_date)
        ReturnRate    : montant retourné / montant acheté
    """
    sales = sales.dropna(subset=["Customer ID"])
    if reference_date is None:
        reference_date = sales["InvoiceDate"].max() + pd.Timedelta(days=1)

    g = sales.groupby("Customer ID")
    customers = pd.DataFrame(
        {
            "Recency": (reference_date - g["InvoiceDate"].max()).dt.days,
            "Frequency": g["Invoice"].nunique(),
            "Monetary": g["Amount"].sum(),
            "NbProducts": g["StockCode"].nunique(),
            "Tenure": (reference_date - g["InvoiceDate"].min()).dt.days,
            "Country": g["Country"].agg(lambda s: s.mode().iat[0]),
        }
    )
    customers["AvgBasket"] = customers["Monetary"] / customers["Frequency"]

    if returns is not None and len(returns):
        returned = (
            returns.dropna(subset=["Customer ID"])
            .loc[lambda r: r["InvoiceDate"] < reference_date]
            .groupby("Customer ID")["Amount"]
            .sum()
        )
        customers["ReturnRate"] = (
            returned.reindex(customers.index).fillna(0) / customers["Monetary"]
        ).clip(upper=1)
    else:
        customers["ReturnRate"] = 0.0

    customers.index = customers.index.astype(int)
    return customers


def rfm_scores(customers: pd.DataFrame, n_bins: int = 5) -> pd.DataFrame:
    """Discrétisation RFM par quantiles (scores de 1 à n_bins, n_bins = meilleur)."""
    out = customers.copy()
    # Récence : plus elle est faible, meilleur est le score
    out["R_score"] = pd.qcut(out["Recency"].rank(method="first"), n_bins,
                             labels=range(n_bins, 0, -1)).astype(int)
    out["F_score"] = pd.qcut(out["Frequency"].rank(method="first"), n_bins,
                             labels=range(1, n_bins + 1)).astype(int)
    out["M_score"] = pd.qcut(out["Monetary"].rank(method="first"), n_bins,
                             labels=range(1, n_bins + 1)).astype(int)
    out["RFM_score"] = out["R_score"] + out["F_score"] + out["M_score"]
    return out


def log_transform(customers: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """log(1+x) pour réduire l'asymétrie avant normalisation (indispensable pour K-means)."""
    out = customers.copy()
    for col in columns:
        out[col] = np.log1p(out[col].clip(lower=0))
    return out


def build_regression_dataset(
    sales: pd.DataFrame,
    returns: pd.DataFrame,
    cutoff: str,
    horizon_days: int,
) -> pd.DataFrame:
    """Prépare X (avant cutoff) et les cibles Y (dans les horizon_days après cutoff).

    Cibles :
        FutureSpend : montant dépensé dans la fenêtre future  -> régression linéaire
        Churn       : 1 si aucun achat dans la fenêtre future -> régression logistique
    Seuls les clients actifs avant la coupure sont retenus.
    """
    cutoff_ts = pd.Timestamp(cutoff)
    end_ts = cutoff_ts + pd.Timedelta(days=horizon_days)

    past = sales[sales["InvoiceDate"] < cutoff_ts]
    future = sales[(sales["InvoiceDate"] >= cutoff_ts) & (sales["InvoiceDate"] < end_ts)]
    past_returns = returns[returns["InvoiceDate"] < cutoff_ts]

    X = build_customer_features(past, past_returns, reference_date=cutoff_ts)

    future_spend = (
        future.dropna(subset=["Customer ID"])
        .groupby("Customer ID")["Amount"]
        .sum()
    )
    future_spend.index = future_spend.index.astype(int)

    X["FutureSpend"] = future_spend.reindex(X.index).fillna(0)
    X["Churn"] = (X["FutureSpend"] == 0).astype(int)
    return X
