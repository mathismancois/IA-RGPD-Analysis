"""
gdpr_config.py — Paramètres de l'étape 6 (score RGPD par politique)
====================================================================

Rôle
----
1. Rendre accessibles les modules de l'étape 0 (config, split, évaluation)
   et de l'étape 5 (lecture des réponses du LLM).
2. Définir les 9 mentions RGPD notées, leur catégorie OPP-115 et leur poids.
3. Définir où se trouvent les prédictions de test de chaque modèle.

Tous les scripts de ce dossier commencent par :
    import gdpr_config  # noqa: F401  (doit être importé en premier)

Déroulé
-------
    Étape 1 : accès aux modules des étapes précédentes
    Étape 2 : les mentions RGPD et leurs poids
    Étape 3 : emplacement des prédictions de chaque modèle
    Étape 4 : dossiers de sortie

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""
import sys
from pathlib import Path

# =============================================================================
# ÉTAPE 1 — Accès aux modules des étapes précédentes
# =============================================================================
# Chemins calculés depuis l'emplacement de CE fichier : le script marche quel que soit
# le dossier depuis lequel on le lance.
STEP_DIR = Path(__file__).resolve().parent                 # .../src/Project/6_gdpr_score
PREP_DIR = STEP_DIR.parent / "0_data_preparation"          # split, évaluation
LLM_DIR = STEP_DIR.parent / "5_llm_prompting"              # lecture des réponses du LLM (si l'étape 5 existe)
for folder in (PREP_DIR, LLM_DIR):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from config import PROJECT_DIR, RESULTS_DIR  # noqa: E402  (après la modification de sys.path)

# =============================================================================
# ÉTAPE 2 — Les mentions RGPD notées
# =============================================================================
# Chaque mention de l'article 13 du RGPD est reliée à la catégorie OPP-115 qui en parle.
# Poids :
#   2   = lien direct avec une mention obligatoire de l'article 13
#   1   = lien partiel (la catégorie OPP-115 couvre la mention, mais pas seulement elle)
#   0.5 = bonne pratique, pas une mention de l'article 13
# Non mesurables avec OPP-115 (donc absentes) : base légale, droit de réclamation auprès de la CNIL.
# Do Not Track est exclu : signal de navigateur issu du contexte américain, sans lien avec le RGPD.
#   (mention en français, catégorie OPP-115, poids)
MENTIONS = [
    ("Finalités du traitement", "First Party Collection/Use", 2),
    ("Destinataires des données", "Third Party Sharing/Collection", 2),
    ("Durée de conservation", "Data Retention", 2),
    ("Droits d'accès, rectification, effacement", "User Access, Edit and Deletion", 2),
    ("Opposition, retrait du consentement", "User Choice/Control", 2),
    ("Identité et contact du responsable", "Other", 1),
    ("Transferts hors UE", "International and Specific Audiences", 1),
    ("Sécurité des données (bonne pratique)", "Data Security", 0.5),
    ("Information en cas de changement (bonne pratique)", "Policy Change", 0.5),
]

# Une mention est « couverte » par une politique si au moins MIN_SEGMENTS de ses segments
# sont classés dans la catégorie correspondante.
MIN_SEGMENTS = 1

# =============================================================================
# ÉTAPE 3 — Prédictions de test de chaque modèle
# =============================================================================
# Fichiers .npz (probabilités P_test + seuils réglés sur la validation) écrits par les étapes 1, 3, 4,
# et réponses brutes du LLM (.jsonl) écrites par l'étape 5. Un dossier absent est simplement ignoré.
# Noms des dossiers = OUTPUT_DIR des configs de chaque étape (supervised_config, cnn_config, bert_config).
PREDICTION_SOURCES = {
    "Classique (étape 1)": RESULTS_DIR / "1_supervised" / "predictions",     # <modèle>.npz
    "CNN (étape 3)": RESULTS_DIR / "3_cnn" / "predictions",                  # <variante>_seed<s>.npz
    "Transformer (étape 4)": RESULTS_DIR / "4_transformers" / "predictions",  # <modèle>_seed<s>.npz
    "LLM (étape 5)": RESULTS_DIR / "5_llm" / "responses",                     # <config>_test.jsonl
}

# =============================================================================
# ÉTAPE 4 — Dossiers de sortie
# =============================================================================
# Même convention que les autres étapes : results/<n°>_<nom> et figures/<n°>_<nom>.
OUTPUT_DIR = RESULTS_DIR / "6_gdpr_score"
STEP_FIGURES_DIR = PROJECT_DIR / "figures" / "6_gdpr_score"
