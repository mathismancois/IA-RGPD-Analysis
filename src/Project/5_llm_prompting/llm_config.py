"""
llm_config.py — Paramètres et chemins de l'étape 5 (LLM en zero-shot et few-shot)
==================================================================================

Rôle
----
1. Rendre accessibles les modules de l'étape 0 (config, split, évaluation).
2. Définir le LLM utilisé, sa quantification, les configurations de prompt
   comparées, la génération et les dossiers de sortie.

Tous les scripts de ce dossier commencent par :
    import llm_config  # noqa: F401  (doit être importé en premier)

Déroulé
-------
    Étape 1 : accès aux modules de l'étape 0
    Étape 2 : modèle et quantification
    Étape 3 : configurations de prompt comparées
    Étape 4 : génération et mémoire
    Étape 5 : dossiers de sortie

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""
import sys
from pathlib import Path

# =============================================================================
# ÉTAPE 1 — Accès aux modules de l'étape 0
# =============================================================================
STEP_DIR = Path(__file__).resolve().parent                 # .../src/Project/5_llm_prompting
PREP_DIR = STEP_DIR.parent / "0_data_preparation"
if str(PREP_DIR) not in sys.path:
    sys.path.insert(0, str(PREP_DIR))

from config import PROJECT_DIR, RESULTS_DIR, SEED  # noqa: E402  (après la modification de sys.path)

# =============================================================================
# ÉTAPE 2 — Modèle et quantification
# =============================================================================
# Qwen3-8B (Alibaba, 2025) : modèle d'instruction open-source de 8 milliards de paramètres,
# téléchargé automatiquement depuis HuggingFace au premier lancement (≈ 16 Go sur disque).
MODEL_ID = "Qwen/Qwen3-8B"
MODEL_SHORT = "qwen3_8b"            # préfixe des noms de modèles dans results.csv

# Quantification 4 bits (bitsandbytes, format NF4) : chaque poids est stocké sur 4 bits au
# lieu de 16, soit ≈ 5-6 Go de VRAM au lieu de ≈ 16 Go. Perte de qualité faible pour un 8B.
#   "4bit" : recommandé pour 8-12 Go de VRAM ; "8bit" : ≈ 9 Go ; "none" : fp16, ≈ 16 Go
QUANTIZATION = "4bit"

# Qwen3 peut « réfléchir » à voix haute avant de répondre (mode thinking). Désactivé ici :
# la tâche ne demande pas de raisonnement long, et des centaines de jetons de réflexion
# par segment multiplieraient le temps de calcul.
ENABLE_THINKING = False

# =============================================================================
# ÉTAPE 3 — Configurations de prompt comparées
# =============================================================================
#   prompt "names"       : la consigne liste seulement les noms des 10 catégories
#   prompt "definitions" : la consigne donne aussi une définition courte de chaque catégorie
#   k                    : nombre d'exemples annotés PAR CATÉGORIE ajoutés au prompt (0 = zero-shot)
CONFIGS = {
    "zs_names": {"prompt": "names", "k": 0},
    "zs_definitions": {"prompt": "definitions", "k": 0},
    "fs_k1": {"prompt": "definitions", "k": 1},
    "fs_k3": {"prompt": "definitions", "k": 3},
    "fs_k5": {"prompt": "definitions", "k": 5},
}
MAX_EXAMPLE_WORDS = 80      # les exemples few-shot sont choisis parmi les segments courts du train
EXAMPLES_SEED = SEED        # tirage des exemples : le même à chaque exécution

# =============================================================================
# ÉTAPE 4 — Génération et mémoire
# =============================================================================
MAX_NEW_TOKENS = 64         # une liste JSON de quelques catégories tient largement en 64 jetons
# Taille des lots adaptée à la longueur du prompt : on traite au plus TOKENS_PER_BATCH jetons
# de prompt à la fois (le cache d'attention grossit avec la longueur). Réduire si
# « CUDA out of memory », augmenter si la carte a de la marge.
TOKENS_PER_BATCH = 3000
MAX_BATCH_SIZE = 8

# =============================================================================
# ÉTAPE 5 — Dossiers de sortie
# =============================================================================
STEP_NAME = "5_llm"                                        # nom de l'étape dans results.csv
OUTPUT_DIR = RESULTS_DIR / "5_llm"                         # réponses brutes, prompts, résumés
STEP_FIGURES_DIR = PROJECT_DIR / "figures" / "5_llm"
