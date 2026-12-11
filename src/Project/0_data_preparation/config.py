"""
config.py — Paramètres partagés par toutes les étapes du projet
================================================================

Rôle
----
Contient les variables IDENTIQUE dans tous les scripts  – chemins des fichiers
— seed
— liste des catégories
— proportions du split.

Si changer un paramètre, le faire uniquement ici.
Les autres scripts importent ce fichier.

Contenu
-------
    Étape 1 : chemins des données OPP-115 et des sorties
    Étape 2 : paramètres des données (seuil d'accord, catégories)
    Étape 3 : paramètres du split et de la reproductibilité

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""
# =============================================================================
# IMPORTS
# =============================================================================
from pathlib import Path


# =============================================================================
# ÉTAPE 1 — Chemins des dossiers du projet
# =============================================================================
#
#   introia_grp9_rgpd/
#   ├── data/                         <- DATA_DIR
#   └── src/
#       └── Project/                  <- PROJECT_DIR
#           └── 0_data_preparation/   <- PREP_DIR

PREP_DIR = Path(__file__).resolve().parent      # .../src/Project/0_data_preparation
PROJECT_DIR = PREP_DIR.parent                    # .../src/Project
REPO_ROOT = PROJECT_DIR.parents[1]               # racine du dépôt (deux niveaux au-dessus de Project)

# =============================================================================
# ÉTAPE 1 — Chemins OPP-115 et sorties
# =============================================================================

# Dossier dataset
DATA_DIR = PROJECT_DIR / "dataset"

# Entrées (OPP-115)
POLICIES_DIR = DATA_DIR / "sanitized_policies"   # textes des politiques, segments séparés par "|||"
CONSOLIDATION_DIR = DATA_DIR / "consolidation"   # annotations fusionnées des 3 annotateurs

# Sorties
SEGMENTS_CSV = DATA_DIR / "opp115_usable_segments.csv"      # produit par prepare_data.py
SPLIT_DIR = DATA_DIR / "splits"                             # produit par train_test_policies_splitting.py
FIGURES_DIR = PROJECT_DIR / "figures" / "0_data_analysis"   # produit par dataset_analysis.py
RESULTS_DIR = PROJECT_DIR / "results"                       # produit par evaluation.py
RESULTS_CSV = RESULTS_DIR / "results.csv"                   # une ligne par modèle évalué


# =============================================================================
# ÉTAPE 2 — Paramètres des données
# =============================================================================

# Seuil de consolidation : OPP-115 fournit trois niveaux d'accord entre annotateurs ("0.5", "0.75" ou "1.0")
CONSOLIDATION_THRESHOLD = "0.75"

# Séparateur des catégories du CSV
LABEL_SEP = "|"

# Les 10 catégories d'OPP-115
# Ordre utilisé pour les graphs
CATEGORIES = [
    "First Party Collection/Use",
    "Third Party Sharing/Collection",
    "User Choice/Control",
    "User Access, Edit and Deletion",
    "Data Retention",
    "Data Security",
    "Policy Change",
    "Do Not Track",
    "International and Specific Audiences",
    "Other",
]


# =============================================================================
# ÉTAPE 3 — Split dataset et reprod
# =============================================================================

# Seed utilisée partout
SEED = 73

# Proportions de split sur le nombre de POLITIQUES (pas de segments) :
# 115 politiques => 80 train / 12 validation / 23 test.
SPLIT_RATIOS = {"train": 0.7, "val": 0.1, "test": 0.2}
