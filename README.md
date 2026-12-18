# Hôtel Rideau : avis clients (projet UA3)

Projet intégrateur UA3 du cours **Collecte et nettoyage des données**, réalisé en travail individuel par **Yacine Lezoul**.

- Code source : https://github.com/lezoul/Hotel-Rideau
- Application de démonstration : https://hotel-rideau.streamlit.app/

L'Hôtel Rideau (Ottawa, entreprise fictive) veut savoir si ses données clients sont fiables, ce qui relie profil, dépenses et satisfaction, et ce que disent vraiment les commentaires.

## Résultats clés

| | |
|---|---|
| Lignes au départ | 211 |
| Après doublons | 200 |
| Après validation | 177 |
| Après vérification (fichier propre) | **171** |
| Corrélation note ↔ polarité | 0,68 (0,84 sans les 5 avis ironiques) |
| Corrélation la plus forte avec un sens métier | Âge ↔ Nb_Sejours = -0,54 |

## Livrables de l'énoncé

| Livrable demandé | Emplacement |
|---|---|
| Notebook exécuté `Nom_Prenom_UA3.ipynb` | `notebooks/Lezoul_Yacine_UA3.ipynb` |
| Fichier `avis_clients_propres.xlsx` | `data/processed/avis_clients_propres.xlsx` |

Les autres fichiers (annexe E, scripts, app) sont un bonus.

## Structure

```
Hotel-Rideau/
├── data/
│   ├── raw/          avis_clients_hotel_rideau.xlsx      (export brut, jamais modifié)
│   ├── interim/      rapport_validation.xlsx, journal_rejets.xlsx   (régénérés)
│   └── processed/    avis_clients_propres.xlsx, avis_sentiments.xlsx, avis_anonymes.xlsx, avis_camembert.xlsx
├── src/
│   ├── extraction_validation.py   Phase 1 : lecture, validation, vérification
│   ├── nettoyage.py               Phase 2 : normalisation, doublons, fichier propre
│   └── sentiments.py              Phase 3 : TextBlob-fr, classement, ironie
├── notebooks/
│   ├── Lezoul_Yacine_UA3.ipynb    Livrable : parties A à D (importe src/)
│   ├── Annexe_Partie_E.ipynb      Valeur ajoutée (utilise src/)
│   └── Annexe_CamemBERT.ipynb     TextBlob face à CamemBERT (scores en cache)
├── app/
│   └── app.py                     Démo Streamlit (bonus)
├── requirements.txt
└── README.md
```

## Démarrage rapide (2 commandes)

```bash
pip install -r requirements.txt
jupyter notebook notebooks/Lezoul_Yacine_UA3.ipynb     # ou : streamlit run app/app.py
```

Prérequis : Python 3.11 ou plus récent. Les commandes se lancent depuis la racine du projet. Un environnement virtuel est recommandé (`python -m venv .venv`, puis `.venv\Scripts\activate` sous Windows).

## Architecture

La logique métier est **uniquement dans `src/`**. Les notebooks et l'app importent ces fonctions et ne les redéfinissent pas. Dans le notebook principal, un commentaire en tête de cellule indique le script où se trouve chaque fonction utilisée.

| Phase | Script | Entrée | Sortie |
|---|---|---|---|
| 1. Extraction et validation | `src/extraction_validation.py` | `data/raw/` | `data/interim/rapport_validation.xlsx` |
| 2. Nettoyage et transformation | `src/nettoyage.py` | `data/raw/` | `data/processed/avis_clients_propres.xlsx`, `data/interim/journal_rejets.xlsx` |
| 3. Sentiments et chargement | `src/sentiments.py` | `data/processed/avis_clients_propres.xlsx` | `data/processed/avis_sentiments.xlsx` |

Pipeline en ligne de commande :

```bash
python src/extraction_validation.py
python src/nettoyage.py            # --recuperer : corrige aussi les formats récupérables (173 lignes au lieu de 171)
python src/sentiments.py
```

L'app Streamlit (bonus) a trois onglets : analyser un avis saisi (TextBlob, et CamemBERT si `torch` est installé), valider une fiche client et explorer les données propres. CamemBERT n'est chargé qu'à la demande ; s'il est absent, la section est simplement masquée. Si `data/processed/` est vide, elle exécute le pipeline en mémoire.

## Déploiement (Streamlit Community Cloud)

1. Pousser le projet sur GitHub (dépôt public, ou privé avec l'accès accordé à Streamlit).
2. Aller sur [share.streamlit.io](https://share.streamlit.io) et se connecter avec GitHub.
3. **Create app** → **Deploy a public app from GitHub**, puis remplir :
   - Repository : `lezoul/Hotel-Rideau`
   - Branch : `main`
   - Main file path : `app/app.py`
   - Advanced settings → Python version : **3.12**
4. **Deploy**. Les dépendances de `requirements.txt` (à la racine) s'installent automatiquement.

L'app lit `data/processed/avis_sentiments.xlsx` (versionné). Si le fichier manque, elle exécute le pipeline à partir de `data/raw/`. Aucun secret ni fichier de configuration n'est nécessaire. Chaque `git push` sur `main` redéploie l'app.

## Démarche

1. **Validation** : une règle par colonne (regex, plages, dates réelles).
2. **Vérification** : cohérence âge / date de naissance et code postal / province.
3. **Nettoyage** : normalisation, doublons, revalidation, export.
4. **Heatmaps** : corrélations globales, comparaison Homme / Femme, redondances.
5. **Sentiments** : TextBlob-fr, validation des scores (une subjectivité de 9,27 est ramenée à 1), détection des erreurs (ironie, mots hors lexique).
6. **Qualité du classement** : précision par rapport à la note, seuils réglés par une boucle à petit pas (contrôlés par validation croisée), sentiment par thème.
7. **Annexe CamemBERT** : comparaison avec un modèle de langue français pré-entraîné (`cmarkea/distilcamembert-base-sentiment`).
8. **Annexe E** : récupération des formats, journal des rejets, indicateurs métier, correction de l'ironie, thèmes, clients à risque, pseudonymisation (Loi 25).
