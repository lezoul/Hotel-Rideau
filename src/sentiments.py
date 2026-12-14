"""Phase 3 — Analyse de sentiments et chargement.

Lit data/processed/avis_clients_propres.xlsx, calcule polarité et subjectivité
(TextBlob-fr), valide les scores, classe les avis et signale l'ironie probable.
Écrit data/processed/avis_sentiments.xlsx.

    python src/sentiments.py
"""
import re

import pandas as pd
from textblob import Blobber
from textblob_fr import PatternAnalyzer, PatternTagger

from nettoyage import PROCESSED

tb = Blobber(pos_tagger=PatternTagger(), analyzer=PatternAnalyzer())

# Mots que le lexique ignore ou interprète mal (valeur ajoutée, partie E)
MOTS_IRONIQUES = r"\b(bravo|génial|super|magnifique|parfait)\b"
FAITS_NEGATIFS = r"\b(bruit|travaux|attente|panne|mur|froid|sale|cassé)\b"
NEGATIFS_HORS_LEXIQUE = r"\b(décevant|décevante|bruyante?|insonorisée?)\b"


def nettoyer_texte(texte):
    texte = texte.lower()
    texte = re.sub(r"https?://\S+|www\.\S+", "", texte)
    texte = re.sub(r"([!?.,])\1+", r"\1", texte)
    return re.sub(r"\s+", " ", texte).strip()


def scorer(texte):
    """(polarité, subjectivité) ramenées dans leurs bornes."""
    p, s = tb(texte).sentiment
    return max(-1.0, min(1.0, p)), max(0.0, min(1.0, s))


def classer(p):
    return "Positif" if p > 0.1 else "Négatif" if p < -0.1 else "Neutre"


def ironie_probable(texte):
    t = texte.lower()
    return bool(re.search(MOTS_IRONIQUES, t) and re.search(FAITS_NEGATIFS, t))


def polarite_corrigee(texte):
    """Polarité TextBlob, inversée si ironie, forcée négative si mot négatif hors lexique."""
    p, _ = scorer(nettoyer_texte(texte))
    if ironie_probable(texte):
        return -abs(p)
    if re.search(NEGATIFS_HORS_LEXIQUE, texte.lower()) and p > -0.3:
        return -0.5
    return p


def analyser(df):
    avis = df.dropna(subset=["Commentaire"]).copy()
    avis = avis[avis["Commentaire"].str.strip() != ""]
    avis["Commentaire_Propre"] = avis["Commentaire"].apply(nettoyer_texte)
    brut = avis["Commentaire_Propre"].apply(lambda t: tb(t).sentiment)
    avis["Hors_Bornes"] = brut.apply(lambda s: not (-1 <= s[0] <= 1 and 0 <= s[1] <= 1))
    scores = avis["Commentaire_Propre"].apply(scorer)
    avis["Polarite"], avis["Subjectivite"] = scores.str[0], scores.str[1]
    avis["Sentiment"] = avis["Polarite"].apply(classer)
    avis["Ironie_Probable"] = avis["Commentaire"].apply(ironie_probable)
    avis["Polarite_Corrigee"] = avis["Commentaire"].apply(polarite_corrigee)
    avis["Sentiment_Corrige"] = avis["Polarite_Corrigee"].apply(classer)
    return avis


def main():
    avis = analyser(pd.read_excel(PROCESSED / "avis_clients_propres.xlsx"))
    avis.to_excel(PROCESSED / "avis_sentiments.xlsx", index=False)
    print(f"{len(avis)} avis analysés, {avis['Ironie_Probable'].sum()} ironies probables")
    print(f"corr(Note, Polarité)          = {avis['Note_Satisfaction'].corr(avis['Polarite']):.2f}")
    print(f"corr(Note, Polarité corrigée) = {avis['Note_Satisfaction'].corr(avis['Polarite_Corrigee']):.2f}")
    print(f"-> {PROCESSED / 'avis_sentiments.xlsx'}")


if __name__ == "__main__":
    main()
