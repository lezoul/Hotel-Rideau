"""Démo Streamlit : tester la validation et l'analyse de sentiments (TextBlob et CamemBERT).

    streamlit run app/app.py
"""
import importlib.util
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

st.set_page_config(page_title="Hôtel Rideau : démo", page_icon="🏨", layout="wide")
st.title("🏨 Hôtel Rideau : démo du pipeline")
st.caption("Bonus hors livrable : on réutilise les fonctions des scripts de src/.")

# CamemBERT est facultatif : sans torch ni transformers, la section est masquée et l'app ne plante pas
MODELE_CAMEMBERT = "cmarkea/distilcamembert-base-sentiment"
CAMEMBERT_DISPO = all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers"))


@st.cache_resource(show_spinner="Chargement de CamemBERT (une seule fois)...")
def charger_camembert():
    from transformers import pipeline  # import tardif : torch n'est chargé qu'à la première demande
    return pipeline("text-classification", model=MODELE_CAMEMBERT)


def noter_camembert(texte):
    """Probabilité de chaque nombre d'étoiles (1 à 5) selon CamemBERT."""
    sortie = charger_camembert()(texte, top_k=None)
    return pd.Series({int(d["label"][0]): d["score"] for d in sortie}).sort_index()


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

        st.divider()
        st.subheader("Comparaison avec CamemBERT")
        if not CAMEMBERT_DISPO:
            st.info("CamemBERT n'est pas installé sur ce serveur (torch et transformers absents). "
                    "Voir le notebook Annexe_CamemBERT pour la comparaison complète.")
        elif st.toggle("Comparer avec CamemBERT, un modèle de langue français pré-entraîné", value=False):
            try:
                probas = noter_camembert(texte)
                etoiles = int(probas.idxmax())
                score_cb = (float(probas @ probas.index.to_numpy()) - 3) / 2   # 1 étoile = -1, 5 étoiles = +1
                k1, k2, k3 = st.columns(3)
                k1.metric("Étoiles prédites", f"{etoiles} / 5")
                k2.metric("Score CamemBERT", f"{score_cb:+.2f}")
                k3.metric("Sentiment CamemBERT", "Positif" if etoiles >= 4 else "Négatif" if etoiles <= 2 else "Neutre")
                st.bar_chart(probas.rename(lambda k: f"{k} étoile{'s' if k > 1 else ''}").rename("Probabilité"))
                st.caption("TextBlob additionne la valeur des mots d'un dictionnaire ; CamemBERT lit la phrase entière. "
                           "Il repère mieux les plaintes sans mot négatif connu (wifi, bruit), mais reste trompé par l'ironie.")
            except Exception as erreur:  # modèle non téléchargeable, mémoire insuffisante...
                st.warning(f"CamemBERT est indisponible pour le moment ({erreur.__class__.__name__}).")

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
    cache_cb = RACINE / "data" / "processed" / "avis_camembert.xlsx"
    if cache_cb.exists():
        cb = pd.read_excel(cache_cb, index_col="ID_Client")
        lien = df.set_index("ID_Client").join(cb)
        r_tb = lien["Note_Satisfaction"].corr(lien["Polarite"])
        r_cb = lien["Note_Satisfaction"].corr(lien["Etoiles_Esperees"])
        st.caption(f"Corrélation avec la note : TextBlob {r_tb:.2f}, CamemBERT {r_cb:.2f} (scores précalculés).")
    provinces = st.multiselect("Province", sorted(df["Province"].unique()), default=sorted(df["Province"].unique()))
    vue = df[df["Province"].isin(provinces)]
    st.bar_chart(vue["Sentiment_Corrige"].value_counts())
    st.dataframe(vue[["ID_Client", "Province", "Note_Satisfaction", "Commentaire", "Polarite", "Sentiment_Corrige"]],
                 width="stretch", hide_index=True)
