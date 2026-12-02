"""Chemins et paramètres globaux du projet."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"

RAW_XLSX = DATA_RAW / "online_retail_II.xlsx"
RAW_PARQUET = DATA_PROCESSED / "online_retail.parquet"
CLEAN_PARQUET = DATA_PROCESSED / "transactions_clean.parquet"
RETURNS_PARQUET = DATA_PROCESSED / "returns.parquet"
CUSTOMERS_PARQUET = DATA_PROCESSED / "customers.parquet"

# Codes qui ne sont pas des produits (frais de port, ajustements, etc.)
NON_PRODUCT_CODES = {
    "POST", "DOT", "M", "C2", "D", "S", "B", "BANK CHARGES", "AMAZONFEE",
    "CRUK", "PADS", "ADJUST", "ADJUST2", "TEST001", "TEST002",
}

# Date de coupure pour le découpage temporel (régressions, chapitre 3).
# Variables X calculées AVANT cette date, cibles Y APRÈS : évite la fuite de données.
CUTOFF_DATE = "2011-06-01"
PREDICTION_HORIZON_DAYS = 180

RANDOM_STATE = 42
