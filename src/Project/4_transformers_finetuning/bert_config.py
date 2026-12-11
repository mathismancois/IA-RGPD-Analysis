"""
bert_config.py — Paramètres et chemins de l'étape 4 (fine-tuning de BERT et PrivBERT)
=====================================================================================

Rôle
----
1. Rendre accessibles les modules de l'étape 0 (config, split, évaluation).
2. Définir les modèles pré-entraînés comparés, les dossiers de sortie, le
   matériel et tous les hyperparamètres du fine-tuning.

Tous les scripts de ce dossier commencent par :
    import bert_config  # noqa: F401  (doit être importé en premier)

Déroulé
-------
    Étape 1 : accès aux modules de l'étape 0
    Étape 2 : modèles pré-entraînés comparés
    Étape 3 : dossiers de sortie
    Étape 4 : matériel et mémoire
    Étape 5 : entraînement (fixe)
    Étape 6 : grille et seeds

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""
import sys
from pathlib import Path

# =============================================================================
# ÉTAPE 1 — Accès aux modules de l'étape 0
# =============================================================================
STEP_DIR = Path(__file__).resolve().parent                 # .../src/Project/4_transformers_finetuning
PREP_DIR = STEP_DIR.parent / "0_data_preparation"
if str(PREP_DIR) not in sys.path:
    sys.path.insert(0, str(PREP_DIR))

from config import PROJECT_DIR, RESULTS_DIR, SEED  # noqa: E402  (après la modification de sys.path)

# =============================================================================
# ÉTAPE 2 — Modèles pré-entraînés comparés (identifiants HuggingFace)
# =============================================================================
# Téléchargés automatiquement au premier lancement (≈ 440 Mo chacun), puis
# gardés en cache (~/.cache/huggingface).
#   bert     : BERT base, anglais général (Wikipedia + livres), 110 M de paramètres
#   privbert : RoBERTa base ré-entraîné sur ~1 million de politiques de confidentialité
#              (corpus PrivaSeer, Srinath et al. 2021), même taille que BERT base
# Comparer les deux mesure l'apport d'un pré-entraînement SUR LE DOMAINE.
MODELS = {
    "bert": "bert-base-uncased",
    "privbert": "mukund/privbert",
}
# Tokenizer de secours si le dépôt d'un modèle n'en fournit pas : PrivBERT part de
# RoBERTa base et en garde le vocabulaire.
TOKENIZER_FALLBACK = {"privbert": "roberta-base"}

# =============================================================================
# ÉTAPE 3 — Dossiers de sortie
# =============================================================================
OUTPUT_DIR = RESULTS_DIR / "4_transformers"                # grille, courbes, prédictions
STEP_FIGURES_DIR = PROJECT_DIR / "figures" / "4_transformers"

# =============================================================================
# ÉTAPE 4 — Matériel et mémoire
# =============================================================================
DEVICE = "auto"        # GPU NVIDIA (CUDA) s'il est disponible, sinon CPU (très lent pour BERT)
FP16 = True            # précision mixte sur GPU : ~2x moins de mémoire et plus rapide (ignoré sur CPU)
BATCH_SIZE = 16        # adapté à 8-12 Go de VRAM avec 256 tokens et fp16
GRAD_ACCUMULATION = 1  # passer à 2 avec BATCH_SIZE = 8 si la mémoire manque (même batch effectif)

# =============================================================================
# ÉTAPE 5 — Entraînement (paramètres fixes)
# =============================================================================
MAX_LEN = 256          # tokens par segment ; 2 % des segments dépassent ~256 tokens (étape 0)
MAX_EPOCHS = 6         # le fine-tuning converge en quelques epochs
PATIENCE = 2           # arrêt si la macro-F1 de validation ne progresse plus pendant 2 epochs
WARMUP_RATIO = 0.1     # le learning rate monte de 0 à sa valeur pendant les 10 % premiers pas
WEIGHT_DECAY = 0.01    # régularisation standard d'AdamW pour BERT
MAX_GRAD_NORM = 1.0    # écrêtage des gradients : évite les mises à jour trop brutales
POS_WEIGHT = True      # même perte pondérée qu'à l'étape 3 (catégories rares)

# =============================================================================
# ÉTAPE 6 — Grille et seeds
# =============================================================================
LR_GRID = [2e-5, 3e-5, 5e-5]           # valeurs recommandées par l'article de BERT (Devlin et al. 2019)
SEEDS = [SEED, SEED + 1, SEED + 2]     # 73, 74, 75
STEP_NAME = "4_transformers"           # nom de l'étape dans results.csv
