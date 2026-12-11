"""
unsupervised_config.py — Paramètres et chemins de l'étape 2 (apprentissage non supervisé)
==========================================================================================

Rôle
----
1. Rendre accessibles les modules de l'étape 0 (config, split, évaluation) et
   de l'étape 1 (résumé des meilleurs hyperparamètres de la LogReg).
2. Définir les dossiers de sortie et les paramètres de l'étape 2.

Tous les scripts de ce dossier commencent par :
    import unsupervised_config  # noqa: F401  (doit être importé en premier)

Déroulé
-------
    Étape 1 : ajout de 0_data_preparation/ au chemin Python
    Étape 2 : dossiers de sortie de l'étape 2
    Étape 3 : paramètres des méthodes non supervisées

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""
import sys
from pathlib import Path

# =============================================================================
# ÉTAPE 1 — Accès aux modules des étapes précédentes
# =============================================================================
STEP_DIR = Path(__file__).resolve().parent                 # .../src/Project/2_unsupervised_learning
PREP_DIR = STEP_DIR.parent / "0_data_preparation"          # étape 0 : config, split, évaluation
if str(PREP_DIR) not in sys.path:
    sys.path.insert(0, str(PREP_DIR))

from config import PROJECT_DIR, RESULTS_DIR, SEED  # noqa: E402  (import après la modification de sys.path)

# Résumé de l'étape 1 : meilleurs hyperparamètres de la LogReg (pour l'expérience « thèmes comme features »)
SUPERVISED_SUMMARY = RESULTS_DIR / "1_supervised" / "summary.json"

# =============================================================================
# ÉTAPE 2 — Dossiers de sortie de l'étape 2
# =============================================================================
OUTPUT_DIR = RESULTS_DIR / "2_unsupervised"                # tableaux, assignations, coordonnées t-SNE
STEP_FIGURES_DIR = PROJECT_DIR / "figures" / "2_unsupervised"

# =============================================================================
# ÉTAPE 3 — Paramètres
# =============================================================================
RANDOM_STATE = SEED

# Balayage du nombre de thèmes / clusters
K_RANGE = list(range(5, 21))      # k = 5, 6, ..., 20
K_DETAIL = 10                     # analyse détaillée : autant de thèmes que de catégories annotées

# Représentation TF-IDF pour le non supervisé (différente de l'étape 1) :
# on retire les mots outils anglais ("the", "and", "we"...) pour que les thèmes soient lisibles,
# et les mots présents dans plus de 50 % des segments ("information", "privacy"...) qui
# apparaîtraient dans tous les thèmes sans rien distinguer.
TFIDF_PARAMS = {"stop_words": "english", "min_df": 5, "max_df": 0.5, "sublinear_tf": True}

N_SVD_COMPONENTS = 100            # dimensions de la réduction SVD avant KMeans (LSA)
N_TOP_WORDS = 10                  # mots affichés par thème / cluster

# Expérience « thèmes comme features » (évaluée avec le protocole commun)
FEATURE_STEP_NAME = "2_topic_features"   # nom de l'étape dans results.csv
FEATURE_K_VALUES = [10, 20]              # nombres de thèmes testés comme features
