# RetailMind : système d'aide à la décision e-commerce

> Mini-projet Data Mining · 3DNI  · Groupe 1 · 2026
> Membre : Oueslati eya

RetailMind analyse **plus d'un million de transactions** d'une boutique en ligne britannique (2009-2011) pour répondre à quatre questions métier. Le projet couvre les **cinq chapitres du cours** sur un seul jeu de données :

| Question métier | Technique | Chapitre |
|---|---|---|
| Comment passer des données brutes à la connaissance ? | Processus KDD (fil conducteur du projet) | 1 |
| Comment rendre les données exploitables ? | Nettoyage, valeurs manquantes et extrêmes, RFM, normalisation | 2 |
| Combien va dépenser un client ? Va-t-il partir ? | Régressions linéaire et logistique, simples et multiples | 3 |
| Qui sont mes clients ? | Histogrammes, CAH, CDH (DIANA), K-means, K-medoids | 4 |
| Que lui recommander ? | Règles d'association (Apriori) **par segment** | 5 |

**Point original :** les algorithmes ne sont pas juxtaposés, ils s'enchaînent. Le clustering définit des segments, les règles d'association sont extraites **à l'intérieur de chaque segment**, et l'application recommande ces produits aux clients que la régression logistique juge « à risque ».

![Segmentation](retailmind/reports/screenshots/2_segmentation.jpg)

---

## Processus KDD

```
 Sélection        Prétraitement       Transformation        Data Mining                 Interprétation
┌───────────┐    ┌──────────────┐    ┌───────────────┐    ┌──────────────────────┐    ┌────────────────┐
│ Online    │ ─► │ doublons,    │ ─► │ RFM, log,     │ ─► │ Clustering           │ ─► │ Segments       │
│ Retail II │    │ retours,     │    │ normalisation,│    │ Régressions          │    │ Prédictions    │
│ (UCI)     │    │ valeurs      │    │ scores 1-5    │    │ Règles d'association │    │ Recommandations│
└───────────┘    │ extrêmes     │    └───────────────┘    └──────────────────────┘    │ (Streamlit)    │
                 └──────────────┘                                                      └────────────────┘
   notebook 01       notebook 01          notebook 01        notebooks 02 · 03 · 04          app/
```

## Structure du dépôt

```
retailmind/
├── app/main.py                          # Application Streamlit (4 onglets)
├── data/
│   ├── raw/                             # online_retail_II.xlsx (non versionné)
│   └── processed/                       # fichiers Parquet générés (non versionnés)
├── models/                              # modèles entraînés .joblib (générés par les notebooks)
├── notebooks/
│   ├── 01_exploration_pretraitement.ipynb   # chapitres 1 et 2
│   ├── 02_clustering.ipynb                  # chapitre 4
│   ├── 03_regression.ipynb                  # chapitre 3
│   └── 04_regles_association.ipynb          # chapitre 5
├── reports/
│   ├── figures/                         # graphiques exportés par les notebooks
│   └── screenshots/                     # captures de l'application
├── src/
│   ├── config.py                        # chemins et paramètres
│   ├── data_loader.py                   # chargement / conversion Parquet
│   ├── preprocessing.py                 # nettoyage tracé étape par étape
│   ├── features.py                      # variables client, RFM, découpage temporel
│   └── clustering.py                    # DIANA codé à la main, évaluation, nommage
└── requirements.txt
```

## Installation

Prérequis : Python 3.10 ou plus récent (testé avec Python 3.12, pandas 3.1, scikit-learn 1.9).

```bash
git clone https://github.com/<votre-compte>/retailmind.git
cd retailmind
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS : source .venv/bin/activate)
pip install -r requirements.txt
```

## Données

Télécharger **Online Retail II** (voir [data/README.md](data/README.md)), placer `online_retail_II.xlsx` dans `data/raw/`, puis :

```bash
python -m src.data_loader
```

## Utilisation

1. Exécuter les notebooks **dans l'ordre** (01 → 02 → 03 → 04). Chacun produit les fichiers dont le suivant a besoin.

```bash
jupyter notebook notebooks/
```

   Ou bien sans interface :

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_exploration_pretraitement.ipynb 02_clustering.ipynb 03_regression.ipynb 04_regles_association.ipynb
```

2. Lancer l'application, puis ouvrir http://localhost:8501.

   **Windows (le plus simple)** : double-cliquer sur `lancer_app.bat`.

   *(Facultatif)* `python demo_src.py [1|2|3|4]` exécute les fonctions de `src/` une par une et affiche leur résultat (chargement, nettoyage, variables client, clustering).

   **Ou dans un terminal**, depuis la racine du projet (`retailmind/`), avec l'environnement virtuel activé :

```bash
python -m streamlit run app/main.py
```

> Si vous obtenez l'erreur « streamlit n'est pas reconnu », c'est que l'environnement virtuel n'est pas activé ou que vous n'êtes pas dans le dossier `retailmind`. Utilisez `lancer_app.bat` ou `.\.venv\Scripts\python.exe -m streamlit run app/main.py`.

| Onglet | Contenu |
|---|---|
| 📊 Exploration | indicateurs clés, CA mensuel, distributions |
| 👥 Segmentation | clients projetés par ACP, poids et profil des segments |
| 🔮 Prédiction | probabilité de départ, dépense prévue, segment d'un client |
| 🧺 Recommandation | règles d'association globales ou par segment, filtrables par produit |

---

## Résultats

### 1. Prétraitement (chapitre 2)

| Étape | Lignes avant | Lignes après | Supprimées |
|---|---:|---:|---:|
| Suppression des doublons | 1 067 371 | 1 033 036 | 34 335 |
| Séparation des retours / annulations | 1 033 036 | 1 010 539 | 22 497 |
| Prix ≤ 0 | 1 010 539 | 1 007 913 | 2 626 |
| Codes non-produits (frais de port…) | 1 007 913 | 1 003 417 | 4 496 |

- **22,8 %** des lignes n'ont pas de `Customer ID`. Elles sont conservées pour les règles d'association (le panier existe) et exclues de l'analyse client.
- Les retours ne sont pas jetés : ils servent à calculer un **taux de retour** par client.
- Les grosses commandes sont réelles (grossistes). Elles ne sont pas supprimées, mais leur asymétrie est corrigée par une transformation **log(1+x)**.
- Résultat : **5 852 clients** décrits par 7 variables (Récence, Fréquence, Montant, Panier moyen, Nb produits, Ancienneté, Taux de retour).

### 2. Clustering (chapitre 4)

| Méthode | Silhouette ↑ | Davies-Bouldin ↓ | Temps |
|---|---:|---:|---:|
| **K-means** | **0,334** | 1,108 | 0,3 s |
| CAH (Ward) | 0,286 | **1,071** | 1,2 s |
| K-medoids (FasterPAM) | 0,216 | 1,493 | 1,8 s |
| DIANA (descendante, éch. 1 500) | 0,232 | 1,483 | 13,6 s |

k = 3 est retenu (meilleure silhouette entre 3 et 6). K-means est choisi pour l'application : c'est le plus rapide, il obtient le meilleur score et il peut affecter un nouveau client à un segment.

| Segment | % clients | % CA | Récence médiane | Commandes (médiane) |
|---|---:|---:|---:|---:|
| **Champions** | 40 % | **88,7 %** | 31 j | 8 |
| **Nouveaux** | 14 % | 3,1 % | 31 j | 1 |
| **Perdus** | 46 % | 8,2 % | 380 j | 2 |

> 40 % des clients génèrent 89 % du chiffre d'affaires : c'est le principe de Pareto, confirmé par les données.

### 3. Régression (chapitre 3)

Les variables sont calculées **avant** le 01/06/2011 et les cibles **dans les 180 jours suivants**, pour éviter toute fuite de données.

| Modèle | Cible | Résultat (jeu de test) |
|---|---|---|
| Linéaire simple | log(dépense future) ~ log(montant passé) | R² = 0,28 |
| Linéaire multiple | log(dépense future) ~ 6 variables | R² = 0,36 |
| Linéaire multiple, acheteurs seulement | dépense si le client rachète | R² = 0,53 |
| Logistique simple | churn ~ récence | AUC = 0,78 |
| Logistique multiple | churn ~ 6 variables | **AUC = 0,805**, rappel = 77 % |

- **Multicolinéarité détectée et corrigée** : le VIF de Montant atteignait 189, car Panier moyen = Montant ÷ Fréquence. Après retrait de `AvgBasket`, tous les VIF sont inférieurs à 5.
- **Odds ratio** : chaque mois de récence supplémentaire multiplie la cote de départ par **1,26**.
- **Modèle en deux parties** : dépense espérée = P(rachat) × dépense si rachat, avec la **correction de Duan** du biais de retransformation logarithmique.

### 4. Règles d'association (chapitre 5)

- 30 772 paniers × 300 produits les plus vendus, support minimal 2 %.
- 382 itemsets fréquents et **130 règles** (lift > 1, confiance ≥ 30 %).
- Apriori : 45,9 s · FP-Growth : 4,2 s, pour les **mêmes itemsets**.
- Exemple : *{assiettes Red Spotty} → {gobelets Red Spotty}*, confiance 67 %.

| Segment | Paniers | Règles | Lift max |
|---|---:|---:|---:|
| Champions | 23 511 | 79 | 25,8 |
| Nouveaux | 1 246 | 72 | 23,6 |
| Perdus | 4 144 | 13 | 26,5 |

Des règles **invisibles dans l'analyse globale** apparaissent par segment. Par exemple, les *Nouveaux* achètent ensemble les pansements « Circus Parade » et « Strongman » (lift 12,7), et les *Perdus* associent les deux sets de pâtisserie (lift 8,7).

---

## Captures d'écran

| Exploration | Prédiction | Recommandation |
|---|---|---|
| ![](retailmind/reports/screenshots/1_exploration.jpg) | ![](retailmind/reports/screenshots/3_prediction.jpg) | ![](retailmind/reports/screenshots/4_recommandation.jpg) |

## Limites et perspectives

- **Données anciennes (2009-2011)** et **concentrées sur le Royaume-Uni** : les comportements peuvent avoir changé.
- **Pas de données démographiques** (âge, région…) : la segmentation repose uniquement sur le comportement d'achat.
- **Clients grossistes** : quelques très gros clients faussent les moyennes. La régression linéaire sous-estime la dépense totale d'environ 27 %.
- **Silhouette modérée (0,33)** : les segments se chevauchent, ce qui est fréquent avec des données clients réelles.
- **Règles limitées aux 300 produits les plus vendus**, pour garder un temps de calcul raisonnable.
- Perspectives : modèles non linéaires (forêts aléatoires), segmentation dynamique dans le temps, recommandations personnalisées par client.

## Source des données

Chen, D. (2019). *Online Retail II* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D (licence CC BY 4.0).
