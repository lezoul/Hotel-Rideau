"""Phase 1 — Extraction et validation.

Lit l'export brut (data/raw), applique les règles de validation et les
vérifications de cohérence, puis écrit un rapport dans data/interim.

    python src/extraction_validation.py
"""
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
RAW = RACINE / "data" / "raw" / "avis_clients_hotel_rideau.xlsx"
INTERIM = RACINE / "data" / "interim"

DATE_EXTRACTION = datetime(2026, 11, 24)
REF_PROVINCE = {"ON": "KLMNP", "QC": "GHJ", "NB": "E", "MB": "R", "BC": "V", "NS": "B"}


# --- Validation (une fonction par colonne) ---------------------------------
def valider_nom(v):
    return isinstance(v, str) and bool(re.fullmatch(r"[A-Za-zÀ-ÖØ-öø-ÿ\s-]{2,50}", v))

def valider_courriel(v):
    motif = r"[A-Za-z0-9_%+-]+(\.[A-Za-z0-9_%+-]+)*@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"
    return isinstance(v, str) and bool(re.fullmatch(motif, v))

def valider_telephone(v):
    return isinstance(v, str) and bool(re.fullmatch(r"\d{10}", v))

def valider_code_postal(v):
    return isinstance(v, str) and bool(re.fullmatch(r"[A-Z]\d[A-Z] \d[A-Z]\d", v))

def valider_date_naissance(v):
    if not isinstance(v, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
        return False
    try:
        return datetime.strptime(v, "%Y-%m-%d") < DATE_EXTRACTION
    except ValueError:
        return False

def _entier_entre(v, mini, maxi):
    return isinstance(v, str) and bool(re.fullmatch(r"-?\d+", v.strip())) and mini <= int(v) <= maxi

def valider_age(v):
    return _entier_entre(v, 0, 120)

def valider_montant(v):
    try:
        return float(v) > 0
    except (TypeError, ValueError):
        return False

def valider_note(v):
    return _entier_entre(v, 1, 5)


REGLES = {
    "Nom": valider_nom,
    "Courriel": valider_courriel,
    "Telephone": valider_telephone,
    "Code_Postal": valider_code_postal,
    "Date_Naissance": valider_date_naissance,
    "Age": valider_age,
    "Montant_Depense": valider_montant,
    "Note_Satisfaction": valider_note,
}

def valider_client(client):
    return {col: regle(client.get(col)) for col, regle in REGLES.items()}


# --- Vérification (lignes valides seulement) -------------------------------
def age_calcule(date_naissance):
    d = datetime.strptime(date_naissance, "%Y-%m-%d")
    passe = (DATE_EXTRACTION.month, DATE_EXTRACTION.day) >= (d.month, d.day)
    return DATE_EXTRACTION.year - d.year - (0 if passe else 1)

def verifier_age(client):
    return int(client["Age"]) == age_calcule(client["Date_Naissance"])

def verifier_province(client):
    return client["Code_Postal"][0] in REF_PROVINCE.get(client["Province"], "")


# --- Pipeline de la phase ---------------------------------------------------
def extraire(chemin=RAW):
    """Tout est lu en texte pour valider les valeurs telles que saisies."""
    return pd.read_excel(chemin, dtype=str)

def rapport(df):
    """Ajoute Valide, Verifie et Raisons (liste des règles en échec) à chaque ligne."""
    res = pd.DataFrame([valider_client(r) for _, r in df.iterrows()], index=df.index)
    out = df.copy()
    out["Valide"] = res.all(axis=1)
    raisons = res.apply(lambda r: [c for c, ok in r.items() if not ok], axis=1)
    ok_age = out.apply(lambda r: r["Valide"] and verifier_age(r), axis=1)
    ok_prov = out.apply(lambda r: r["Valide"] and verifier_province(r), axis=1)
    raisons = [
        r + ([] if not v or a else ["verifier_age"]) + ([] if not v or p else ["verifier_province"])
        for r, v, a, p in zip(raisons, out["Valide"], ok_age, ok_prov)
    ]
    out["Verifie"] = ok_age & ok_prov
    out["Raisons"] = [", ".join(r) for r in raisons]
    return out


def main():
    df = extraire()
    rap = rapport(df)
    INTERIM.mkdir(parents=True, exist_ok=True)
    rap.to_excel(INTERIM / "rapport_validation.xlsx", index=False)
    print(f"{len(df)} lignes lues, {(~rap['Valide']).sum()} invalides, "
          f"{(rap['Valide'] & ~rap['Verifie']).sum()} incohérentes")
    print("Invalides par colonne :")
    for col in REGLES:
        print(f"  {col:18} {rap['Raisons'].str.contains(col).sum()}")
    print(f"-> {INTERIM / 'rapport_validation.xlsx'}")


if __name__ == "__main__":
    main()
