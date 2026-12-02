"""Chargement du dataset Online Retail II (étape « Sélection » du processus KDD).

Usage (une seule fois, après avoir placé le .xlsx dans data/raw/) :
    python -m src.data_loader
"""
import pandas as pd

from src.config import DATA_PROCESSED, RAW_PARQUET, RAW_XLSX

COLUMN_TYPES = {
    "Invoice": "string",
    "StockCode": "string",
    "Description": "string",
    "Country": "string",
}


def convert_xlsx_to_parquet() -> pd.DataFrame:
    """Lit les deux feuilles du fichier Excel, les concatène et les sauvegarde en Parquet."""
    if not RAW_XLSX.exists():
        raise FileNotFoundError(
            f"{RAW_XLSX} introuvable. Voir data/README.md pour le téléchargement."
        )
    print("Lecture du fichier Excel (2 à 4 minutes)...")
    sheets = pd.read_excel(RAW_XLSX, sheet_name=None, dtype=COLUMN_TYPES)
    df = pd.concat(sheets.values(), ignore_index=True)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(RAW_PARQUET, index=False)
    print(f"{len(df):,} lignes sauvegardées dans {RAW_PARQUET}")
    return df


def load_raw() -> pd.DataFrame:
    """Charge le dataset brut (Parquet s'il existe, sinon conversion depuis le .xlsx)."""
    if RAW_PARQUET.exists():
        return pd.read_parquet(RAW_PARQUET)
    return convert_xlsx_to_parquet()


if __name__ == "__main__":
    convert_xlsx_to_parquet()
