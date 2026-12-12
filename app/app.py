"""Démo Streamlit — tester la validation et l'analyse de sentiments.

    streamlit run app/app.py
"""
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from extraction_validation import REF_PROVINCE, valider_client, verifier_age, verifier_province  # noqa: E402
from nettoyage import normaliser  # noqa: E402
from extraction_validation import extraire  # noqa: E402
from nettoyage import nettoyer  # noqa: E402
from sentiments import analyser, classer, ironie_probable, nettoyer_texte, polarite_corrigee, scorer  # noqa: E402

st.set_page_config(page_title="Hôtel Rideau — démo", page_icon="🏨", layout="wide")
st.title("🏨 Hôtel Rideau — démo du pipeline")
st.caption("Bonus hors livrable : on réutilise les fonctions des scripts de src/.")

onglet_avis, onglet_client, onglet_donnees = st.tabs(["💬 Analyser un avis", "🧾 Valider un client", "📊 Données propres"])

# --- 1. Sentiment ------------------------------------------------------------
with onglet_avis:
    exemples = [
        "L'accueil est magnifique !!!",
        "Le wifi ne fonctionnait pas, très décevant.",
        "Bravo pour le bruit des travaux à 7 h du matin, vraiment parfait.",
        "Chambre au 3e étage, vue sur le stationnement.",
    ]
    choix = st.selectbox("Exemple", ["(saisir mon propre avis)"] + exemples)
    texte = st.text_area("Avis client", "" if choix.startswith("(") else choix, height=90)
    if texte.strip():
        propre = nettoyer_texte(texte)
        pol, sub = scorer(propre)
        pol_c = polarite_corrigee(texte)
        st.write("**Texte nettoyé** :", f"`{propre}`")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Polarité", f"{pol:+.2f}")
        c2.metric("Subjectivité", f"{sub:.2f}")
        c3.metric("Sentiment TextBlob", classer(pol))
        c4.metric("Sentiment corrigé", classer(pol_c), delta=None if pol_c == pol else f"{pol_c - pol:+.2f}")
        if ironie_probable(texte):
            st.warning("Ironie probable : un mot élogieux accompagne un fait négatif. La polarité a été inversée.")

# --- 2. Validation -------------------------------------------------------------
with onglet_client:
    with st.form("client"):
        a, b = st.columns(2)
        nom = a.text_input("Nom", "Marie-Ève Roy")
        courriel = b.text_input("Courriel", " MARIE.ROY@GMAIL.COM ")
        tel = a.text_input("Téléphone", "613-555-1234")
        cp = b.text_input("Code postal", "k1a0b1")
        province = a.selectbox("Province", list(REF_PROVINCE))
        naissance = b.text_input("Date de naissance (AAAA-MM-JJ)", "1990-05-10")
        age = a.text_input("Âge", "36")
        montant = b.text_input("Montant dépensé", "850.50")
        note = a.text_input("Note (1 à 5)", "4")
        normal = b.checkbox("Normaliser avant de valider", value=True)
        envoyer = st.form_submit_button("Valider")
    if envoyer:
        client = pd.DataFrame([{
            "Nom": nom, "Courriel": courriel, "Telephone": tel, "Code_Postal": cp, "Province": province,
            "Date_Naissance": naissance, "Age": age, "Montant_Depense": montant, "Note_Satisfaction": note,
        }])
        if normal:
            client = normaliser(client)
        ligne = client.iloc[0]
        res = valider_client(ligne)
        st.dataframe(pd.DataFrame({"Valeur": [ligne[c] for c in res], "Valide": [("✅" if v else "❌") for v in res.values()]},
                                  index=list(res)), width="stretch")
        if all(res.values()):
            ok_age, ok_prov = verifier_age(ligne), verifier_province(ligne)
            st.write(f"Vérification âge : {'✅' if ok_age else '❌ incohérent avec la date de naissance'}")
            st.write(f"Vérification province : {'✅' if ok_prov else '❌ code postal d’une autre province'}")
            if ok_age and ok_prov:
                st.success("Client valide et vérifié.")
        else:
            st.error("Client invalide : corriger les champs marqués ❌.")
    st.caption(f"Date de référence de l'âge : 2026-11-24 (aujourd'hui : {date.today()})")

# --- 3. Données ----------------------------------------------------------------
with onglet_donnees:
    @st.cache_data
    def charger():
        """Lit la sortie du pipeline, ou exécute le pipeline si elle n'existe pas encore."""
        chemin = RACINE / "data" / "processed" / "avis_sentiments.xlsx"
        if chemin.exists():
            return pd.read_excel(chemin)
        propre, _, _ = nettoyer(extraire())
        return analyser(propre)

    df = charger()
    c1, c2, c3 = st.columns(3)
    c1.metric("Avis analysés", len(df))
    c2.metric("Note moyenne", f"{df['Note_Satisfaction'].mean():.2f}")
    c3.metric("Ironies repérées", int(df["Ironie_Probable"].sum()))
    provinces = st.multiselect("Province", sorted(df["Province"].unique()), default=sorted(df["Province"].unique()))
    vue = df[df["Province"].isin(provinces)]
    st.bar_chart(vue["Sentiment_Corrige"].value_counts())
    st.dataframe(vue[["ID_Client", "Province", "Note_Satisfaction", "Commentaire", "Polarite", "Sentiment_Corrige"]],
                 width="stretch", hide_index=True)
