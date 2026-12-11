"""
dataset_analysis.py — Étape 0.3 : analyse dataset OPP-115
==========================================================================

Rôle
----
Produire les figures qui décrivent le jeu de données
Chaque figure répond à une question :

    01_category_distribution.png  Les catégories sont-elles équilibrées ?
                                  -> non : justifie la macro-F1 et class_weight
    02_labels_per_segment.png     Combien de catégories par segment ?
                                  -> souvent plusieurs : la tâche est multi-label
    03_segment_length.png         Quelle longueur font les segments ?
                                  -> choix de la longueur max des modèles (BERT)
    04_category_cooccurrence.png  Quelles catégories apparaissent ensemble ?
                                  -> explique certaines confusions des modèles
    05_segments_per_policy.png    Quelle taille font les politiques ?
                                  -> justifie le split par politique
    02_split_distribution.png     Le split est-il équilibré ?
                                  -> vérifie train / val / test

Figures enregistrées dans src/Project/figures/

Déroulé
-------
    Étape 1 : style commun des figures
    Étape 2 : une fonction par figure (01 à 05)
    Étape 3 : enchaînement (main)

Prérequis : prepare_data.py, puis train_test_policies_splitting.py (pour la figure 02).

Utilisation
-----------
    python dataset_analysis.py          # enregistre les figures
    python dataset_analysis.py --show   # les affiche aussi à l'écran

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""

# =============================================================================
# IMPORTS
# =============================================================================
import argparse
import json

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import CATEGORIES, FIGURES_DIR, SEED
from train_test_policies_splitting import (SPLITS, describe_split, label_matrix,
                                           load_segments, split_path)


# =============================================================================
# ÉTAPE 1 — Style figures (by Claude)
# =============================================================================

# Couleurs et mise en page
SURFACE = "#fcfcfb"          # fond
TEXT = "#0b0b0b"             # titres et annotations importantes
TEXT_SECONDARY = "#52514e"   # sous-titres, axes, valeurs
MUTED = "#898781"            # traits d'axes
GRID = "#e1e0d9"             # grille
BLUE = "#2a78d6"             # couleur unique quand il n'y a qu'une série
SPLIT_COLORS = {"train": "#2a78d6", "val": "#eb6834", "test": "#1baf7a"}
# Dégradé d'une seule teinte (clair = faible, foncé = fort) pour la heatmap
SEQUENTIAL = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

# Noms raccourcis pour les axes (les noms complets restent dans config.CATEGORIES)
SHORT_NAMES = {
    "First Party Collection/Use": "First Party Collection/Use",
    "Third Party Sharing/Collection": "Third Party Sharing/Collection",
    "User Choice/Control": "User Choice/Control",
    "User Access, Edit and Deletion": "User Access, Edit & Deletion",
    "Data Retention": "Data Retention",
    "Data Security": "Data Security",
    "Policy Change": "Policy Change",
    "Do Not Track": "Do Not Track",
    "International and Specific Audiences": "International & Specific Aud.",
    "Other": "Other",
}

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.size": 10,
    "text.color": TEXT,
    "axes.labelcolor": TEXT_SECONDARY,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.edgecolor": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "legend.frameon": False,
})


def _save(fig, name: str, show: bool):
    """
    Enregistre la figure en PNG
    """

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"    -> {path.name}")
    if not show:
        plt.close(fig)


def _subtitle(ax, text: str):
    """Ajoute un sous-titre gris sous le titre : la lecture à retenir de la figure."""
    ax.text(0, 1.02, text, transform=ax.transAxes, fontsize=9.5, color=TEXT_SECONDARY, va="bottom")


# =============================================================================
# ÉTAPE 2 — Une fonction par figure
# =============================================================================

# -----------------------------------------------------------------------------
# Figure 01 — Nombre de segments par catégorie
# -----------------------------------------------------------------------------
def plot_category_distribution(Y: np.ndarray, show=False) -> pd.Series:
    """
    Barres horizontales : nombre (et part) de segments contenant chaque catégorie.
    """
    counts = pd.Series(Y.sum(axis=0), index=CATEGORIES).sort_values()   # somme par colonne
    share = counts / len(Y)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh([SHORT_NAMES[c] for c in counts.index], counts.values, height=0.7, color=BLUE)
    # Valeur au bout de chaque barre : nombre de segments et part du total
    for i, (n, p) in enumerate(zip(counts.values, share.values)):
        ax.text(n + counts.max() * 0.01, i, f"{n}  ({p:.1%})", va="center", fontsize=9, color=TEXT_SECONDARY)

    ax.set_xlabel("Nombre de segments")
    ax.set_xlim(0, counts.max() * 1.18)      # place à droite pour les valeurs
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.set_title("Les catégories sont très déséquilibrées", pad=22)
    _subtitle(ax, f"Segments contenant chaque catégorie, sur {len(Y)} segments "
                  f"(un segment peut en avoir plusieurs). Rapport max/min : ×{counts.max() / counts.min():.0f}")
    _save(fig, "01_category_distribution.png", show)
    return counts


# -----------------------------------------------------------------------------
# Figure 03 — Longueur des segments
# -----------------------------------------------------------------------------
def plot_segment_length(df: pd.DataFrame, show=False) -> pd.Series:
    """
    Histogramme de la longueur des segments, en mots.
    """
    words = df["text"].str.split().str.len()
    median, p95 = words.median(), words.quantile(0.95)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(words, bins=np.arange(0, words.max() + 10, 10), color=BLUE, edgecolor=SURFACE, linewidth=0.6)
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.12)                     # place pour les étiquettes au-dessus des barres
    # Lignes verticales : médiane et 95e centile
    for value, label in ((median, "médiane"), (p95, "95e centile")):
        ax.axvline(value, color=TEXT, linestyle="--", linewidth=1)
        ax.text(value + 4, top * 1.05, f"{label} : {value:.0f} mots", fontsize=9, color=TEXT)

    ax.set_xlabel("Longueur du segment (mots)")
    ax.set_ylabel("Nombre de segments")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.set_title("La plupart des segments font moins de 150 mots" if p95 < 150
                 else f"95 % des segments font moins de {p95:.0f} mots", pad=22)
    _subtitle(ax, f"Max : {words.max()} mots. {(words > 200).mean():.1%} des segments dépassent ~200 mots "
                  "(≈ 256 tokens BERT)")
    _save(fig, "03_segment_length.png", show)
    return words


# -----------------------------------------------------------------------------
# Figure 04 — Co-occurrence des catégories
# -----------------------------------------------------------------------------
def plot_cooccurrence(Y: np.ndarray, show=False) -> pd.DataFrame:
    """
    Heatmap : parmi les segments d'une catégorie (ligne), part qui contient
    aussi une autre catégorie (colonne). C'est la probabilité P(colonne | ligne).
    """
    # --- Calcul de la matrice conditionnelle ---------------------------------
    co = Y.T @ Y
    totals = np.diag(co).astype(float)
    cond = co / totals[:, None]
    np.fill_diagonal(cond, np.nan)

    # Catégories triées de la plus fréquente à la plus rare
    order = np.argsort(-totals)
    cond = cond[np.ix_(order, order)]
    names = [SHORT_NAMES[CATEGORIES[i]] for i in order]

    # --- Tracé ---------------------------------------------------------------
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue_seq", SEQUENTIAL)
    cmap.set_bad(GRID)                                   # cases NaN (diagonale) en gris
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(cond * 100, cmap=cmap, vmin=0, vmax=np.nanmax(cond) * 100)

    # Valeur en % dans chaque case (sauf diagonale et valeurs < 0.5 %)
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j and cond[i, j] >= 0.005:
                value = cond[i, j] * 100
                # texte clair sur case foncée, texte foncé sur case claire
                ax.text(j, i, f"{value:.0f}", ha="center", va="center", fontsize=8,
                        color=SURFACE if value > np.nanmax(cond) * 55 else TEXT)

    ax.set_xticks(range(len(names)), names, rotation=40, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("... contiennent aussi cette catégorie")
    ax.set_ylabel("Parmi les segments de cette catégorie ...")
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("% des segments de la ligne", color=TEXT_SECONDARY)
    cbar.outline.set_visible(False)

    # Sous-titre : l'exemple le plus marquant, pour apprendre à lire la figure
    i, j = np.unravel_index(np.nanargmax(cond), cond.shape)
    ax.set_title("Certaines catégories vont souvent ensemble", pad=22)
    _subtitle(ax, f"Lecture : {cond[i, j]:.0%} des segments « {names[i]} » "
                  f"contiennent aussi « {names[j]} »")
    _save(fig, "04_category_cooccurrence.png", show)
    return pd.DataFrame(co, index=CATEGORIES, columns=CATEGORIES)


# -----------------------------------------------------------------------------
# Figure 05 — Nombre de segments par politique
# -----------------------------------------------------------------------------
def plot_segments_per_policy(df: pd.DataFrame, show=False) -> pd.Series:
    """
    Histogramme de la taille des politiques (en segments).
    """
    sizes = df.groupby("policy").size()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(sizes, bins=np.arange(0, sizes.max() + 5, 5), color=BLUE, edgecolor=SURFACE, linewidth=0.6)
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.12)                     # place pour l'étiquette au-dessus des barres
    ax.axvline(sizes.median(), color=TEXT, linestyle="--", linewidth=1)
    ax.text(sizes.median() + 1.5, top * 1.05, f"médiane : {sizes.median():.0f} segments",
            fontsize=9, color=TEXT)

    ax.set_xlabel("Nombre de segments dans la politique")
    ax.set_ylabel("Nombre de politiques")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.set_title(f"La taille des politiques varie de {sizes.min()} à {sizes.max()} segments", pad=22)
    _subtitle(ax, f"{len(sizes)} politiques. Un split par politique (et non par segment) "
                  "évite qu'un même site soit en train et en test")
    _save(fig, "05_segments_per_policy.png", show)
    return sizes


# -----------------------------------------------------------------------------
# Figure 02 — Répartition des catégories dans train / val / test
# -----------------------------------------------------------------------------
def plot_split_distribution(df: pd.DataFrame, split: dict, show=False) -> pd.DataFrame:
    """
    Barres groupées : part de chaque catégorie dans train, validation et test.
    """
    summary = describe_split(df, split)
    # Part des segments de chaque ensemble qui contiennent chaque catégorie
    shares = summary.loc[CATEGORIES].div(summary.loc["segments"], axis=1) * 100
    shares = shares.loc[shares["train"].sort_values().index]

    y = np.arange(len(shares))
    h = 0.26                                          # épaisseur d'une barre
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for k, name in enumerate(SPLITS):
        n_seg = summary.loc["segments", name]
        n_pol = summary.loc["policies", name]
        ax.barh(y + (1 - k) * h, shares[name], height=h * 0.9, color=SPLIT_COLORS[name],
                label=f"{name} ({n_pol} politiques, {n_seg} segments)")

    ax.set_yticks(y, [SHORT_NAMES[c] for c in shares.index])
    ax.set_xlabel("% des segments de l'ensemble")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.legend(loc="lower right")

    # Titre et sous-titre : ce qui est garanti (minimum par catégorie) et le plus grand écart
    gaps = shares.max(axis=1) - shares.min(axis=1)
    worst = gaps.idxmax()
    min_count = int(summary.loc[CATEGORIES].min().min())
    ax.set_title(f"Chaque catégorie a au moins {min_count} segments dans chaque ensemble", pad=22)
    _subtitle(ax, f"Split par politique 70/10/20, seed {split['seed']}. Plus grand écart entre ensembles : "
                  f"{gaps.max():.1f} points ({SHORT_NAMES[worst]})")
    _save(fig, "02_split_distribution.png", show)
    return summary


# =============================================================================
# ÉTAPE 3 — Enchaînement
# =============================================================================
def main(show=False, seed=SEED):
    """
    Génère les 6 figures et le tableau dataset_summary.csv.

    Args:
        show: afficher les figures à l'écran en plus de les enregistrer.
        seed: seed du split à décrire dans la figure 02.
    """
    # Chargement des segments et de la matrice multi-label
    df = load_segments()
    Y = label_matrix(df)
    print(f"{len(df)} segments, {df['policy'].nunique()} politiques. Figures dans {FIGURES_DIR}")

    # Figures 01 à 05 : sur tout le dataset
    plot_category_distribution(Y, show)
    plot_segment_length(df, show)
    plot_cooccurrence(Y, show)
    plot_segments_per_policy(df, show)

    # Figure 02 et tableau récapitulatif : nécessitent le split sauvegardé
    path = split_path(seed)
    if path.exists():
        split = json.loads(path.read_text(encoding="utf-8"))
        summary = plot_split_distribution(df, split, show)
        summary["total"] = summary.sum(axis=1)
        summary.to_csv(FIGURES_DIR / "dataset_summary.csv")
        print("    -> dataset_summary.csv")
    else:
        print(f"[!] {path.name} introuvable : lancer train_test_policies_splitting.py pour la figure 02")

    if show:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Figures d'analyse du dataset OPP-115 (Grp 9).")
    parser.add_argument("--show", action="store_true", help="Affiche les figures en plus de les sauvegarder.")
    parser.add_argument("--seed", type=int, default=SEED, help=f"Seed du split à décrire. Défaut : {SEED}")
    args = parser.parse_args()
    main(args.show, args.seed)
