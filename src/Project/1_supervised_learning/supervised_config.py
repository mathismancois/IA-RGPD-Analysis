"""
supervised_config.py — Paramètres et chemins de l'étape 1 (apprentissage supervisé)
====================================================================================

Rôle
----
1. Rendre accessibles les modules de l'étape 0 (config, split, évaluation),
   qui se trouvent dans le dossier voisin 0_data_preparation/.
2. Définir les dossiers de sortie propres à l'étape 1.

Tous les scripts de ce dossier commencent par :
    import supervised_config  # noqa: F401  (doit être importé en premier)

Déroulé
-------
    Étape 1 : ajout de 0_data_preparation/ au chemin Python
    Étape 2 : dossiers de sortie de l'étape 1
    Étape 3 : paramètres communs de l'étape 1

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""
import sys
from pathlib import Path

# =============================================================================
# ÉTAPE 1 — Accès aux modules de l'étape 0
# =============================================================================
# Python ne cherche les modules que dans le dossier du script lancé. On ajoute
# donc 0_data_preparation/ à la liste des dossiers de recherche (sys.path),
# ce qui permet ensuite : from evaluation import evaluate_with_validation
STEP_DIR = Path(__file__).resolve().parent                 # .../src/Project/1_supervised_learning
PREP_DIR = STEP_DIR.parent / "0_data_preparation"          # .../src/Project/0_data_preparation
if str(PREP_DIR) not in sys.path:
    sys.path.insert(0, str(PREP_DIR))

from config import PROJECT_DIR, RESULTS_DIR, SEED  # noqa: E402  (import après la modification de sys.path)

# =============================================================================
# ÉTAPE 2 — Dossiers de sortie de l'étape 1
# =============================================================================
OUTPUT_DIR = RESULTS_DIR / "1_supervised"                  # résultats de recherche, prédictions, modèles
CV_DIR = OUTPUT_DIR / "cv_results"                         # un CSV par modèle : toutes les combinaisons testées
PREDICTIONS_DIR = OUTPUT_DIR / "predictions"               # probabilités val/test de chaque modèle (.npz)
MODELS_DIR = OUTPUT_DIR / "models"                         # modèles entraînés (.joblib)
STEP_FIGURES_DIR = PROJECT_DIR / "figures" / "1_supervised"

# =============================================================================
# ÉTAPE 3 — Paramètres communs
# =============================================================================
STEP_NAME = "1_baseline"          # nom de l'étape dans results.csv (comme les baselines Dummy)
ABLATION_STEP_NAME = "1_ablation" # lignes de l'ablation dans results.csv
N_FOLDS = 5                       # nombre de folds de la validation croisée par politique
CV_SCORING = "f1_macro"           # métrique optimisée par la recherche (cohérente avec evaluation.py)
N_JOBS = -1                       # nombre de cœurs utilisés (-1 = tous)
RANDOM_STATE = SEED
