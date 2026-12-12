"""Phase 2 — Nettoyage et transformation.

Normalise, supprime les doublons, revalide et revérifie, puis écrit :
  - data/processed/avis_clients_propres.xlsx  (lignes valides et vérifiées)
  - data/interim/journal_rejets.xlsx          (lignes écartées et raison)

    python src/nettoyage.py              # strict, comme l'énoncé
    python src/nettoyage.py --recuperer  # récupère aussi les valeurs corrigeables
"""
import re
import sys
from datetime import datetime

import pandas as pd

from extraction_validation import INTERIM, RACINE, extraire, rapport

PROCESSED = RACINE / "data" / "processed"


def normaliser(df):
    """Normalisation demandée par l'énoncé (A4.1)."""
    df = df.copy()
    df["Courriel"] = df["Courriel"].str.strip().str.lower()
    df["Telephone"] = df["Telephone"].str.replace(r"\D", "", regex=True)
    cp = df["Code_Postal"].str.upper().str.replace(r"\s", "", regex=True)
    df["Code_Postal"] = cp.where(cp.str.len() != 6, cp.str[:3] + " " + cp.str[3:])
    return df


def recuperer(df):
    """Valeur ajoutée : corrige les valeurs dont l'intention est sans ambiguïté."""
    df = df.copy()
    # Indicatif +1 : 11 chiffres commençant par 1 -> 10 chiffres
    tel = df["Telephone"]
    df["Telephone"] = tel.where(~(tel.str.len().eq(11) & tel.str.startswith("1")), tel.str[1:])
    # Montant au format français : "1 200,50" -> "1200.50"
    df["Montant_Depense"] = df["Montant_Depense"].str.replace(r"\s", "", regex=True).str.replace(",", ".")
    # Date JJ-MM-AAAA -> AAAA-MM-JJ
    def date_iso(v):
        if isinstance(v, str) and re.fullmatch(r"\d{2}-\d{2}-\d{4}", v):
            try:
                return datetime.strptime(v, "%d-%m-%Y").strftime("%Y-%m-%d")
            except ValueError:
                return v
        return v
    df["Date_Naissance"] = df["Date_Naissance"].apply(date_iso)
    # Âge suivi d'une unité : "45 ans" -> "45"
    df["Age"] = df["Age"].str.replace(r"^\s*(\d+)\s*ans?\s*$", r"\1", regex=True)
    return df


def typer(df):
    df = df.copy()
    for col in ["ID_Client", "Age", "Revenu_Annuel", "Nb_Sejours", "Note_Satisfaction"]:
        df[col] = df[col].astype(int)
    df["Montant_Depense"] = df["Montant_Depense"].astype(float)
    df["Date_Naissance"] = pd.to_datetime(df["Date_Naissance"])
    return df.reset_index(drop=True)


def nettoyer(df, avec_recuperation=False):
    """Renvoie (df_propre, journal_rejets, etapes)."""
    etapes = {"Départ": len(df)}
    d = normaliser(df)
    if avec_recuperation:
        d = recuperer(d)
    doublons = d[d.duplicated()].assign(Raisons="doublon")
    d = d.drop_duplicates()
    etapes["Après doublons"] = len(d)

    rap = rapport(d)
    etapes["Après validation"] = int(rap["Valide"].sum())
    etapes["Après vérification"] = int(rap["Verifie"].sum())

    rejets = pd.concat([doublons, rap[~rap["Verifie"]].drop(columns=["Valide", "Verifie"])])
    propre = typer(rap[rap["Verifie"]].drop(columns=["Valide", "Verifie", "Raisons"]))
    return propre, rejets[["ID_Client", "Nom", "Raisons"]], etapes


def main():
    avec = "--recuperer" in sys.argv
    propre, rejets, etapes = nettoyer(extraire(), avec_recuperation=avec)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    INTERIM.mkdir(parents=True, exist_ok=True)
    propre.to_excel(PROCESSED / "avis_clients_propres.xlsx", index=False)
    rejets.to_excel(INTERIM / "journal_rejets.xlsx", index=False)
    for k, v in etapes.items():
        print(f"{k:20} {v}")
    print(f"-> {PROCESSED / 'avis_clients_propres.xlsx'}  ({'avec' if avec else 'sans'} récupération)")


if __name__ == "__main__":
    main()
