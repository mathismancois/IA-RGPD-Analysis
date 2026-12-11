"""
cnn_config.py — Paramètres et chemins de l'étape 3 (CNN texte entraîné from scratch)
=====================================================================================

Rôle
----
1. Rendre accessibles les modules de l'étape 0 (config, split, évaluation).
2. Définir les dossiers de sortie, le matériel (GPU / CPU) et tous les
   hyperparamètres de l'étape 3, fixes ou explorés par la grille.

Tous les scripts de ce dossier commencent par :
    import cnn_config  # noqa: F401  (doit être importé en premier)

Déroulé
-------
    Étape 1 : accès aux modules de l'étape 0
    Étape 2 : dossiers de sortie et fichier GloVe
    Étape 3 : matériel
    Étape 4 : prétraitement du texte
    Étape 5 : entraînement (fixe)
    Étape 6 : grille d'hyperparamètres et seeds

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""
import sys
from pathlib import Path

# =============================================================================
# ÉTAPE 1 — Accès aux modules de l'étape 0
# =============================================================================
STEP_DIR = Path(__file__).resolve().parent                 # .../src/Project/3_cnn_from_scratch
PREP_DIR = STEP_DIR.parent / "0_data_preparation"
if str(PREP_DIR) not in sys.path:
    sys.path.insert(0, str(PREP_DIR))

from config import DATA_DIR, PROJECT_DIR, RESULTS_DIR, SEED  # noqa: E402  (après la modification de sys.path)

# =============================================================================
# ÉTAPE 2 — Dossiers de sortie et fichier GloVe
# =============================================================================
OUTPUT_DIR = RESULTS_DIR / "3_cnn"                         # grille, courbes, prédictions, modèles
STEP_FIGURES_DIR = PROJECT_DIR / "figures" / "3_cnn"

# Embeddings GloVe pré-entraînés (Stanford, Wikipedia 2014 + Gigaword 5, 400 000 mots, 100 dimensions).
# À télécharger une fois : https://nlp.stanford.edu/data/glove.6B.zip (≈ 820 Mo),
# puis extraire glove.6B.100d.txt (≈ 350 Mo) dans data/glove/.
# Si le fichier est absent, seules les variantes à embeddings aléatoires sont entraînées.
GLOVE_PATH = DATA_DIR / "glove" / "glove.6B.100d.txt"

# =============================================================================
# ÉTAPE 3 — Matériel
# =============================================================================
# "auto" : le GPU NVIDIA (CUDA) s'il est disponible, sinon le CPU.
DEVICE = "auto"

# =============================================================================
# ÉTAPE 4 — Prétraitement du texte
# =============================================================================
MAX_LEN = 256          # mots gardés par segment ; 95 % des segments font moins de 163 mots (étape 0)
MIN_FREQ = 2           # un mot doit apparaître au moins 2 fois dans le train pour entrer dans le vocabulaire
EMBEDDING_DIM = 100    # même dimension que GloVe 100d, pour comparer à taille égale

# =============================================================================
# ÉTAPE 5 — Entraînement (paramètres fixes)
# =============================================================================
BATCH_SIZE = 32
MAX_EPOCHS = 40        # plafond ; l'early stopping arrête en général bien avant
PATIENCE = 5           # arrêt si la macro-F1 de validation ne progresse plus pendant 5 epochs
WEIGHT_DECAY = 0.0
POS_WEIGHT = True      # pondère les exemples positifs des catégories rares (équivalent de class_weight)
FILTER_SIZES = (3, 4, 5)   # largeur des filtres : groupes de 3, 4 et 5 mots consécutifs (Kim, 2014)

# =============================================================================
# ÉTAPE 6 — Grille d'hyperparamètres et seeds
# =============================================================================
# Variantes d'embeddings comparées :
#   random         : embeddings initialisés au hasard et appris sur OPP-115 (100 % from scratch)
#   glove_finetune : initialisés avec GloVe, puis ajustés pendant l'entraînement
#   glove_frozen   : GloVe gelé (non modifié), seuls les filtres et la sortie apprennent
EMBEDDING_VARIANTS = ["random", "glove_finetune", "glove_frozen"]

# Grille explorée pour CHAQUE variante (2 x 2 x 2 = 8 configurations)
PARAM_GRID = {
    "lr": [1e-3, 3e-4],          # pas d'apprentissage d'Adam
    "dropout": [0.3, 0.5],       # part des neurones éteints au hasard pendant l'entraînement
    "n_filters": [100, 200],     # nombre de filtres par taille
}

SEEDS = [SEED, SEED + 1, SEED + 2]   # 73, 74, 75 : relance de la meilleure configuration
STEP_NAME = "3_cnn"                  # nom de l'étape dans results.csv
