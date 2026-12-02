"""Application Streamlit RetailMind.

Lancement depuis la racine du projet (après exécution des notebooks 01 à 04) :
    streamlit run app/main.py
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.decomposition import PCA

from src.config import CLEAN_PARQUET, DATA_PROCESSED, MODELS_DIR

st.set_page_config(page_title="RetailMind", page_icon="🛒", layout="wide")

SEGMENTS_PARQUET = DATA_PROCESSED / "customers_segmented.parquet"
REQUIRED = [SEGMENTS_PARQUET, MODELS_DIR / "segmentation.joblib",
            MODELS_DIR / "regression.joblib", MODELS_DIR / "association_rules.joblib"]
missing = [p.name for p in REQUIRED if not p.exists()]
if missing:
    st.error(f"Fichiers manquants : {', '.join(missing)}. Exécutez les notebooks 01 à 04 dans l'ordre.")
    st.stop()


@st.cache_data
def load_customers():
    return pd.read_parquet(SEGMENTS_PARQUET)


@st.cache_data
def load_monthly_sales():
    s = pd.read_parquet(CLEAN_PARQUET, columns=["InvoiceDate", "Amount", "Invoice"])
    return (s.set_index("InvoiceDate").resample("ME")
            .agg({"Amount": "sum", "Invoice": "nunique"})
            .rename(columns={"Amount": "Chiffre d'affaires", "Invoice": "Factures"}))


@st.cache_resource
def load_models():
    return (joblib.load(MODELS_DIR / "segmentation.joblib"),
            joblib.load(MODELS_DIR / "regression.joblib"),
            joblib.load(MODELS_DIR / "association_rules.joblib"))


@st.cache_data
def pca_projection(_X, n):
    return PCA(n_components=2, random_state=42).fit_transform(_X)


customers = load_customers()
seg_model, reg_model, assoc = load_models()
SEG_ORDER = (customers.groupby("Segment")["Monetary"].median()
             .sort_values(ascending=False).index.tolist())
BASE_COLORS = {"Champions": "#2a9d8f", "Nouveaux": "#457b9d", "À risque": "#f4a261", "Perdus": "#e63946"}
SEG_COLORS = {s: next((c for k, c in BASE_COLORS.items() if s.startswith(k)), "#8d99ae")
              for s in SEG_ORDER}

st.title("🛒 RetailMind")
st.caption("Aide à la décision e-commerce · Online Retail II (UCI) · 2009-2011")

tab_explo, tab_seg, tab_pred, tab_reco = st.tabs(
    ["📊 Exploration", "👥 Segmentation", "🔮 Prédiction", "🧺 Recommandation"])

# ---------------------------------------------------------------------------
with tab_explo:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clients identifiés", f"{len(customers):,}".replace(",", " "))
    c2.metric("Chiffre d'affaires", f"£ {customers['Monetary'].sum() / 1e6:.2f} M")
    c3.metric("Panier moyen (médiane)", f"£ {customers['AvgBasket'].median():,.0f}")
    c4.metric("Achats par client (médiane)", f"{customers['Frequency'].median():.0f}")

    monthly = load_monthly_sales()
    st.plotly_chart(px.line(monthly, y="Chiffre d'affaires", markers=True,
                            title="Chiffre d'affaires mensuel (£)"), width="stretch")
    st.caption("Pics de novembre : achats de Noël. Décembre 2011 est incomplet (données arrêtées au 09/12).")
    col = st.selectbox("Distribution d'une variable client",
                       ["Recency", "Frequency", "Monetary", "AvgBasket", "NbProducts", "Tenure"])
    log_x = st.checkbox("Échelle logarithmique", value=col != "Recency")
    st.plotly_chart(px.histogram(customers, x=col, nbins=60, log_x=log_x),
                    width="stretch")

# ---------------------------------------------------------------------------
with tab_seg:
    feats = seg_model["features"]
    X = seg_model["scaler"].transform(np.log1p(customers[feats].clip(lower=0)).to_numpy())
    P = pca_projection(X, len(X))
    plot_df = pd.DataFrame({"Axe 1": P[:, 0], "Axe 2": P[:, 1], "Segment": customers["Segment"].values,
                            "Client": customers.index, "Montant": customers["Monetary"].round(0)})
    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(px.scatter(plot_df, x="Axe 1", y="Axe 2", color="Segment", opacity=0.6,
                                   hover_data=["Client", "Montant"],
                                   category_orders={"Segment": SEG_ORDER},
                                   color_discrete_map=SEG_COLORS,
                                   title="Clients projetés sur les 2 premiers axes de l'ACP"),
                        width="stretch")
    with right:
        share = customers.groupby("Segment").agg(Clients=("Monetary", "size"), CA=("Monetary", "sum"))
        share = share.reindex(SEG_ORDER)
        share["% clients"] = 100 * share["Clients"] / share["Clients"].sum()
        share["% CA"] = 100 * share["CA"] / share["CA"].sum()
        st.plotly_chart(px.bar(share.reset_index().melt(id_vars="Segment", value_vars=["% clients", "% CA"]),
                               x="Segment", y="value", color="variable", barmode="group",
                               labels={"value": "%", "variable": ""},
                               color_discrete_sequence=["#8d99ae", "#1d3557"],
                               title="Poids des segments"), width="stretch")

    st.subheader("Profil médian des segments")
    profile = customers.groupby("Segment")[feats + ["ReturnRate"]].median().reindex(SEG_ORDER)
    st.dataframe(profile.style.format("{:,.1f}").background_gradient(axis=0, cmap="Blues"),
                 width="stretch")

# ---------------------------------------------------------------------------
with tab_pred:
    st.write("Saisissez le profil d'un client (ou chargez un client existant) pour estimer "
             "sa **probabilité de départ** (régression logistique) et sa **dépense sur les "
             "6 prochains mois** (régression linéaire), combinées en une dépense espérée.")
    cid = st.selectbox("Charger un client existant (facultatif)", ["—"] + customers.index.astype(str).tolist())
    base = customers.loc[int(cid)] if cid != "—" else customers.median(numeric_only=True)

    c1, c2, c3 = st.columns(3)
    inputs = {
        "Recency": c1.number_input("Récence (jours depuis le dernier achat)", 0, 1000, int(base["Recency"])),
        "Frequency": c1.number_input("Nombre de commandes", 1, 500, int(base["Frequency"])),
        "Monetary": c2.number_input("Montant total dépensé (£)", 0.0, 1e6, float(round(base["Monetary"], 2))),
        "AvgBasket": c2.number_input("Panier moyen (£)", 0.0, 1e5, float(round(base["AvgBasket"], 2))),
        "NbProducts": c3.number_input("Produits distincts achetés", 1, 5000, int(base["NbProducts"])),
        "Tenure": c3.number_input("Ancienneté (jours)", 0, 1000, int(base["Tenure"])),
        "ReturnRate": c3.slider("Taux de retour", 0.0, 1.0, float(base["ReturnRate"])),
    }
    row = pd.DataFrame([inputs])[reg_model["features"]]
    log_pred = float(reg_model["spend_model"].predict(row)[0])
    spend_if_buy = max(np.exp(log_pred) * reg_model.get("smearing", 1.0) - 1, 0.0)  # correction de Duan
    p_churn = float(reg_model["churn_model"].predict_proba(row)[0, 1])
    expected = (1 - p_churn) * spend_if_buy
    cluster = int(seg_model["kmeans"].predict(
        seg_model["scaler"].transform(np.log1p(pd.DataFrame([inputs])[seg_model["features"]]).to_numpy()))[0])
    segment = seg_model["segment_map"].get(cluster, f"Cluster {cluster}")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Probabilité de départ", f"{p_churn:.0%}", help="Régression logistique multiple")
    m2.metric("Dépense s'il rachète (6 mois)", f"£ {spend_if_buy:,.0f}",
              help="Régression linéaire multiple, entraînée sur les clients qui ont racheté")
    m3.metric("Dépense espérée (6 mois)", f"£ {expected:,.0f}",
              help="P(rachat) × dépense s'il rachète")
    m4.metric("Segment", segment, help="K-means (notebook 02)")
    if p_churn >= 0.5:
        st.warning(f"⚠️ Client à risque : voir l'onglet *Recommandation* pour les produits "
                   f"à proposer au segment **{segment}**.")
    else:
        st.success("Client probablement fidèle.")

# ---------------------------------------------------------------------------
with tab_reco:
    st.write("Règles d'association (Apriori) : *si le panier contient A, proposer B*. "
             "Les règles peuvent être calculées sur tous les clients ou **dans un segment**.")
    scopes = ["Tous les clients"] + [s for s in SEG_ORDER if s in assoc["segments"]]
    c1, c2 = st.columns([1, 2])
    scope = c1.selectbox("Périmètre", scopes)
    rules = pd.DataFrame(assoc["global"] if scope == "Tous les clients" else assoc["segments"][scope])

    if rules.empty:
        st.info("Aucune règle pour ce périmètre.")
    else:
        in_rules = sorted({p for a in rules["antecedents"] for p in a})
        product = c2.selectbox("Produit dans le panier", ["(toutes les règles)"] + in_rules)
        min_lift = st.slider("Lift minimum", 1.0, float(max(rules["lift"].max(), 1.1)), 1.0)
        view = rules[rules["lift"] >= min_lift]
        if product != "(toutes les règles)":
            view = view[view["antecedents"].apply(lambda a: product in a)]
        view = view.assign(Si=view["antecedents"].str.join(" + "),
                           Alors=view["consequents"].str.join(" + "))
        st.dataframe(view[["Si", "Alors", "support", "confidence", "lift"]]
                     .sort_values("lift", ascending=False)
                     .style.format({"support": "{:.3f}", "confidence": "{:.0%}", "lift": "{:.2f}"}),
                     width="stretch", hide_index=True)
        st.caption(f"{len(view)} règle(s) affichée(s) sur {len(rules)}.")
