"""
gdpr_score.py — Calcul du score RGPD d'une politique (étape 6)
==============================================================

Rôle
----
Passer des catégories prédites SEGMENT par segment à une note sur 100 par
POLITIQUE, en deux temps :

    1. couverture : pour chaque politique et chaque mention RGPD,
       la mention est-elle présente ? (au moins MIN_SEGMENTS segment(s) de la
       politique classé(s) dans la catégorie OPP-115 correspondante)
    2. score : somme des poids des mentions couvertes, divisée par la somme de
       tous les poids, ramenée sur 100.

Exemple : une politique qui couvre tout sauf la durée de conservation (poids 2)
obtient 100 x (13 - 2) / 13 = 84,6.

Ce que mesure le score : la COMPLÉTUDE de l'information (la politique parle-t-elle
de chaque sujet exigé ?), pas sa conformité juridique ni la qualité de ce qui est dit.

Le même code sert pour le score « vrai » (étiquettes des juristes) et pour le
score prédit par chaque modèle : seule la matrice d'entrée change.

Déroulé
-------
    Étape 1 : couverture des mentions par politique
    Étape 2 : score sur 100

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""
import numpy as np
import pandas as pd

import gdpr_config  # noqa: F401  (donne accès à 0_data_preparation)
from config import CATEGORIES
from gdpr_config import MENTIONS, MIN_SEGMENTS

MENTION_NAMES = [m[0] for m in MENTIONS]
WEIGHTS = np.array([m[2] for m in MENTIONS], dtype=float)


# =============================================================================
# ÉTAPE 1 — Couverture des mentions par politique
# =============================================================================
def coverage(Y: np.ndarray, policies, min_segments: int = MIN_SEGMENTS) -> pd.DataFrame:
    """
    Indique, pour chaque politique, quelles mentions RGPD elle couvre.

    Étapes :
        1.1 on garde, pour chaque mention, la colonne de Y de sa catégorie OPP-115 ;
        1.2 on compte, par politique, les segments classés dans cette catégorie ;
        1.3 la mention est couverte si ce nombre atteint min_segments.

    Args:
        Y: matrice 0/1 (n_segments, 10), étiquettes des juristes ou prédictions d'un modèle,
            colonnes dans l'ordre de config.CATEGORIES.
        policies: nom de la politique de chaque segment (même ordre que Y).
        min_segments: nombre de segments nécessaires pour couvrir une mention.

    Returns:
        pd.DataFrame: une ligne par politique, une colonne par mention, valeurs 0/1.
    """
    columns = [CATEGORIES.index(category) for _, category, _ in MENTIONS]          # 1.1
    counts = pd.DataFrame(np.asarray(Y)[:, columns], columns=MENTION_NAMES)
    counts["policy"] = list(policies)
    counts = counts.groupby("policy").sum()                                        # 1.2
    return (counts >= min_segments).astype(int)                                    # 1.3


# =============================================================================
# ÉTAPE 2 — Score sur 100
# =============================================================================
def score(covered: pd.DataFrame) -> pd.Series:
    """
    Score RGPD de chaque politique : 100 x (poids des mentions couvertes) / (poids total).

    Args:
        covered: sortie de coverage() (politiques x mentions, 0/1).

    Returns:
        pd.Series: un score entre 0 et 100 par politique.
    """
    values = 100 * (covered[MENTION_NAMES].to_numpy() @ WEIGHTS) / WEIGHTS.sum()
    return pd.Series(values, index=covered.index, name="score")


if __name__ == "__main__":
    # Auto-test : python gdpr_score.py
    Y = np.zeros((4, len(CATEGORIES)), dtype=int)
    Y[0, CATEGORIES.index("First Party Collection/Use")] = 1      # politique A : finalités seulement
    Y[2, :] = 1                                                   # politique B : un segment avec tout
    cov = coverage(Y, ["A", "A", "B", "B"])
    s = score(cov)
    assert abs(s["A"] - 100 * 2 / WEIGHTS.sum()) < 1e-9 and s["B"] == 100
    print(f"[OK] poids total {WEIGHTS.sum():g} ; A = {s['A']:.1f} (finalités seules), B = {s['B']:.0f}")
