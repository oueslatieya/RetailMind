# Données

Le dataset n'est **pas versionné** (43,5 Mo zippé). Pour le récupérer :

1. Télécharger **Online Retail II** sur l'UCI Machine Learning Repository :
   https://archive.ics.uci.edu/dataset/502/online+retail+ii
2. Dézipper et placer `online_retail_II.xlsx` dans `data/raw/`.
3. Lancer la conversion en Parquet (une seule fois, environ 2 à 4 minutes) :

```bash
python -m src.data_loader
```

Cela produit `data/processed/online_retail.parquet`, qui se lit en quelques secondes.

## Description

| Colonne | Type | Description |
|---|---|---|
| Invoice | texte | Numéro de facture (préfixe `C` = annulation) |
| StockCode | texte | Code produit |
| Description | texte | Libellé produit |
| Quantity | entier | Quantité (négative si retour) |
| InvoiceDate | date | Date et heure de la facture |
| Price | réel | Prix unitaire en livres sterling |
| Customer ID | réel | Identifiant client (parfois manquant) |
| Country | texte | Pays du client |

- 1 067 371 lignes, du 01/12/2009 au 09/12/2011
- Licence : CC BY 4.0
- Source : Chen, D. (2019). *Online Retail II*. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D
