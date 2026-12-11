"""
analysis_cnn.py — Étape 3 : figures du CNN texte
================================================

Rôle
----
Transformer les sorties de train_cnn.py en figures pour la présentation.
Ce script n'entraîne rien : il relit les fichiers de results/3_cnn/.
Chaque figure répond à une question :

    01_grid_search.png       Quels hyperparamètres comptent, pour chaque variante d'embeddings ?
    02_learning_curves.png   Comment l'entraînement évolue-t-il ? Où l'early stopping s'arrête-t-il ?
                             Le modèle sur-apprend-il (perte de validation qui remonte) ?
    03_seeds_vs_baselines.png  Le CNN bat-il le TF-IDF de l'étape 1 ? La différence
                             dépasse-t-elle la variation due à la seed ?
    04_f1_per_category.png   Sur quelles catégories le CNN gagne-t-il ou perd-il face au TF-IDF ?

Déroulé
-------
    Étape 1 : chargement des résultats
    Étape 2 : une fonction par figure (01 à 04)
    Étape 3 : enchaînement (main)

Prérequis : train_cnn.py (et l'étape 1 pour les références).

Utilisation
-----------
    python analysis_cnn.py          # enregistre les figures
    python analysis_cnn.py --show   # les affiche aussi

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""

# =============================================================================
# IMPORTS
# =============================================================================
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import cnn_config  # noqa: F401  (doit être importé avant les modules de l'étape 0)
from cnn_config import OUTPUT_DIR, SEEDS, STEP_FIGURES_DIR
from config import CATEGORIES
# Le style des figures est partagé avec l'étape 0 (importer dataset_analysis l'applique)
from dataset_analysis import SHORT_NAMES, TEXT, TEXT_SECONDARY, _subtitle
from evaluation import apply_thresholds, compute_metrics, load_results

VARIANT_COLORS = {"random": "#2a78d6", "glove_finetune": "#eb6834", "glove_frozen": "#1baf7a"}
VARIANT_NAMES = {"random": "CNN, embeddings aléatoires", "glove_finetune": "CNN, GloVe affiné",
                 "glove_frozen": "CNN, GloVe gelé"}
TFIDF_COLOR = "#6250d6"     # référence de l'étape 1 (même modèle pour toutes les figures)
DUMMY_COLOR = "#b5b3ac"


def _save(fig, name: str, show: bool):
    """Enregistre une figure en PNG (200 dpi) dans figures/3_cnn/."""
    STEP_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(STEP_FIGURES_DIR / name, dpi=200, bbox_inches="tight")
    print(f"    -> {name}")
    if not show:
        plt.close(fig)


def _header(fig, title: str, subtitle: str, top: float = 0.9):
    """Titre (la conclusion) et sous-titre (comment lire) d'une figure à plusieurs panneaux."""
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.01, top + 0.005, subtitle, fontsize=9.5, color=TEXT_SECONDARY)


# =============================================================================
# ÉTAPE 1 — Chargement des résultats
# =============================================================================
def load_runs() -> pd.DataFrame:
    """Runs finaux (une ligne par variante et seed) écrits par train_cnn.py."""
    return pd.read_csv(OUTPUT_DIR / "final_runs.csv")


def best_variant(runs: pd.DataFrame) -> str:
    """Variante à la meilleure macro-F1 de VALIDATION moyenne (le test ne sert pas à choisir)."""
    return runs.groupby("variant")["val_macro_f1"].mean().idxmax()


def reference(model: str, split: str = "test") -> pd.Series:
    """Dernière évaluation enregistrée d'un modèle de l'étape 1 (TF-IDF + LogReg, Dummy)."""
    df = load_results(step="1_baseline", split=split)
    return df[df["model"] == model].sort_values("timestamp").iloc[-1]


# =============================================================================
# ÉTAPE 2 — Figures
# =============================================================================

# -----------------------------------------------------------------------------
# Figure 01 — Grille d'hyperparamètres
# -----------------------------------------------------------------------------
def plot_grid_search(show=False) -> pd.DataFrame:
    """
    Une ligne par configuration (lr, dropout, filtres), un point par variante
    d'embeddings : macro-F1 de validation (seuil 0.5, meilleure epoch). Le point
    entouré est la configuration retenue pour chaque variante.

    Returns:
        pd.DataFrame: grid_results.csv.
    """
    grid = pd.read_csv(OUTPUT_DIR / "grid_results.csv")
    grid["config"] = grid.apply(lambda r: f"lr={r['lr']:g}, dropout={r['dropout']:g}, "
                                          f"filtres={int(r['n_filters'])}", axis=1)
    order = grid.groupby("config")["best_val_macro_f1"].mean().sort_values().index
    y = {c: i for i, c in enumerate(order)}
    variants = [v for v in VARIANT_COLORS if v in set(grid["variant"])]

    fig, ax = plt.subplots(figsize=(8.5, 0.9 + 0.45 * len(order)))
    for variant in variants:
        part = grid[grid["variant"] == variant]
        ax.scatter(part["best_val_macro_f1"], [y[c] for c in part["config"]], s=55,
                   color=VARIANT_COLORS[variant], label=VARIANT_NAMES[variant], zorder=3)
        best = part.loc[part["best_val_macro_f1"].idxmax()]
        ax.scatter(best["best_val_macro_f1"], y[best["config"]], s=170, facecolors="none",
                   edgecolors=VARIANT_COLORS[variant], linewidths=1.5, zorder=4)
    ax.set_yticks(range(len(order)), order, fontsize=8.5)
    ax.set_xlabel("macro-F1 de validation (seuil 0.5, meilleure epoch)")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8.5)

    spread = grid.groupby("variant")["best_val_macro_f1"].agg(lambda s: s.max() - s.min()).max()
    ax.set_title(f"Jusqu'à {spread:.2f} de macro-F1 d'écart entre les configurations testées", pad=22)
    _subtitle(ax, f"{len(order)} configurations par variante, seed {SEEDS[0]}, early stopping ; "
                  "cercle = configuration retenue")
    _save(fig, "01_grid_search.png", show)
    return grid


# -----------------------------------------------------------------------------
# Figure 02 — Courbes d'apprentissage
# -----------------------------------------------------------------------------
def plot_learning_curves(runs: pd.DataFrame, show=False) -> pd.DataFrame:
    """
    Deux panneaux, pour le run final de la première seed de chaque variante :
        1. perte d'entraînement (pointillés) et de validation (trait plein) par epoch ;
        2. macro-F1 de validation par epoch, avec l'epoch retenue par l'early stopping.
    Perte de validation qui remonte pendant que celle d'entraînement baisse =
    sur-apprentissage : l'early stopping sert à s'arrêter avant.

    Returns:
        pd.DataFrame: training_curves.csv.
    """
    curves = pd.read_csv(OUTPUT_DIR / "training_curves.csv")
    curves = curves[curves["seed"] == SEEDS[0]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    for variant, part in curves.groupby("variant"):
        color = VARIANT_COLORS[variant]
        ax1.plot(part["epoch"], part["train_loss"], color=color, linestyle="--", linewidth=1.3)
        ax1.plot(part["epoch"], part["val_loss"], color=color, linewidth=2, label=VARIANT_NAMES[variant])
        ax2.plot(part["epoch"], part["val_macro_f1"], color=color, linewidth=2, label=VARIANT_NAMES[variant])
        best_epoch = int(runs[(runs["variant"] == variant) & (runs["seed"] == SEEDS[0])]["best_epoch"].iloc[0])
        best_f1 = part.loc[part["epoch"] == best_epoch, "val_macro_f1"].iloc[0]
        ax2.scatter(best_epoch, best_f1, s=60, color=color, zorder=3)
    ax1.set_title("Perte (pointillés : train ; trait plein : validation)", fontsize=10.5)
    ax1.set_ylabel("BCE pondérée")
    ax2.set_title("macro-F1 de validation (seuil 0.5) ; point = epoch retenue", fontsize=10.5)
    for ax in (ax1, ax2):
        ax.set_xlabel("epoch")
        ax.grid(True)
        ax.set_axisbelow(True)
    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))

    # Epoch où la perte de validation est minimale vs epoch où la macro-F1 de validation est maximale
    best = best_variant(runs)
    part = curves[curves["variant"] == best]
    loss_epoch = int(part.loc[part["val_loss"].idxmin(), "epoch"])
    f1_epoch = int(part.loc[part["val_macro_f1"].idxmax(), "epoch"])
    if f1_epoch > loss_epoch:
        # Cas fréquent : le modèle devient trop sûr de lui (la perte monte) tout en classant mieux (la F1 monte)
        title = (f"La perte de validation est minimale à l'epoch {loss_epoch}, "
                 f"mais la macro-F1 progresse jusqu'à l'epoch {f1_epoch}")
        subtitle = ("Le modèle devient trop confiant (perte en hausse) tout en classant mieux : l'arrêt se fait "
                    f"sur la macro-F1. Run final, seed {SEEDS[0]}, patience 5")
    else:
        title = f"L'entraînement converge en {f1_epoch} epochs ; ensuite la validation se dégrade"
        subtitle = f"Run final, seed {SEEDS[0]} ; arrêt après 5 epochs sans progrès, retour aux meilleurs poids"
    _header(fig, title, subtitle)
    fig.tight_layout(rect=(0, 0.07, 1, 0.88))
    _save(fig, "02_learning_curves.png", show)
    return curves


# -----------------------------------------------------------------------------
# Figure 03 — Variation entre seeds et comparaison aux baselines
# -----------------------------------------------------------------------------
def plot_seeds_vs_baselines(runs: pd.DataFrame, show=False):
    """
    Une ligne par variante : macro-F1 de test de chaque seed (points), moyenne
    (trait vertical) et étendue min-max. Lignes de référence : TF-IDF + LogReg
    (étape 1) et Dummy aléatoire stratifié.
    Si la référence TF-IDF tombe dans l'étendue des seeds, la différence n'est pas
    plus grande que la variation due au hasard de l'initialisation.
    """
    tfidf = reference("tfidf_logreg")["macro_f1"]
    dummy = reference("dummy_stratified")["macro_f1"]
    variants = [v for v in VARIANT_COLORS if v in set(runs["variant"])]

    fig, ax = plt.subplots(figsize=(8.5, 1.4 + 0.75 * len(variants)))
    for i, variant in enumerate(variants[::-1]):
        part = runs[runs["variant"] == variant]["test_macro_f1"]
        color = VARIANT_COLORS[variant]
        ax.plot([part.min(), part.max()], [i, i], color=color, linewidth=2, alpha=0.5)
        ax.scatter(part, [i] * len(part), s=40, color=color, zorder=3)
        ax.plot([part.mean()] * 2, [i - 0.22, i + 0.22], color=color, linewidth=2.5)
        # Moyenne ± écart-type écrite sous les points (évite de chevaucher les lignes de référence)
        ax.text(part.mean(), i - 0.34, f"{part.mean():.3f}" + (f" ± {part.std():.3f}" if len(part) > 1 else ""),
                ha="center", va="center", fontsize=8.5, color=TEXT_SECONDARY)
    # Zone affichée : autour des CNN et de la référence TF-IDF (le Dummy n'est tracé que s'il y tombe)
    x_min = max(0, min(runs["test_macro_f1"].min(), tfidf) - 0.03)
    x_max = max(runs["test_macro_f1"].max(), tfidf) + 0.06
    for value, color, label in ((tfidf, TFIDF_COLOR, "TF-IDF + LogReg (étape 1)"),
                                (dummy, DUMMY_COLOR, "Dummy aléatoire")):
        if x_min <= value <= x_max:
            ax.axvline(value, color=color, linestyle="--", linewidth=1.3)
            ax.text(value, len(variants) - 0.45, f" {label} : {value:.3f}", fontsize=8, color=color,
                    va="bottom")

    ax.set_yticks(range(len(variants)), [VARIANT_NAMES[v] for v in variants[::-1]])
    ax.set_ylim(-0.6, len(variants) - 0.1)
    ax.set_xlim(x_min, x_max)
    ax.set_xlabel("macro-F1 sur le test (seuils réglés sur la validation)")
    ax.grid(axis="x")
    ax.set_axisbelow(True)

    best = best_variant(runs)
    mean_best = runs[runs["variant"] == best]["test_macro_f1"].mean()
    gap = mean_best - tfidf
    verdict = "dépasse" if gap > 0.005 else ("égale" if abs(gap) <= 0.005 else "reste sous")
    ax.set_title(f"Le meilleur CNN ({VARIANT_NAMES[best].split(', ')[1]}) {verdict} le TF-IDF de l'étape 1 "
                 f"({gap:+.3f})", pad=22)
    _subtitle(ax, f"Points = seeds {', '.join(map(str, sorted(runs['seed'].unique())))} ; trait = moyenne ; "
                  f"variante retenue sur la validation. Dummy aléatoire : {dummy:.3f} (hors champ)")
    _save(fig, "03_seeds_vs_baselines.png", show)


# -----------------------------------------------------------------------------
# Figure 04 — F1 par catégorie : meilleur CNN contre TF-IDF
# -----------------------------------------------------------------------------
def plot_f1_per_category(runs: pd.DataFrame, show=False) -> pd.DataFrame:
    """
    Barres groupées : F1 de test par catégorie pour le meilleur CNN (moyenne
    des seeds) et pour TF-IDF + LogReg (étape 1). L'écart est écrit au bout des barres.

    Returns:
        pd.DataFrame: F1 par catégorie des deux modèles et leur écart.
    """
    best = best_variant(runs)
    per_seed = []
    for seed in sorted(runs[runs["variant"] == best]["seed"]):
        pred = np.load(OUTPUT_DIR / "predictions" / f"{best}_seed{seed}.npz")
        m = compute_metrics(pred["Y_test"], apply_thresholds(pred["P_test"], pred["thresholds"]))
        per_seed.append([m[f"f1_{c}"] for c in CATEGORIES])
    cnn = np.mean(per_seed, axis=0)
    ref = reference("tfidf_logreg")
    table = pd.DataFrame({"cnn": cnn, "tfidf_logreg": [ref[f"f1_{c}"] for c in CATEGORIES],
                          "support": [int(ref[f"support_{c}"]) for c in CATEGORIES]}, index=CATEGORIES)
    table["gap"] = table["cnn"] - table["tfidf_logreg"]
    table.round(4).to_csv(OUTPUT_DIR / "f1_per_category_vs_tfidf.csv")
    table = table.sort_values("support")

    y = np.arange(len(table))
    h = 0.38
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.barh(y + h / 2, table["tfidf_logreg"], height=h * 0.9, color=TFIDF_COLOR, label="TF-IDF + LogReg (étape 1)")
    ax.barh(y - h / 2, table["cnn"], height=h * 0.9, color=VARIANT_COLORS[best],
            label=f"{VARIANT_NAMES[best]} (moyenne des seeds)")
    for yi, (_, r) in zip(y, table.iterrows()):
        ax.text(max(r["cnn"], r["tfidf_logreg"]) + 0.01, yi, f"{r['gap']:+.2f}", va="center", fontsize=8.5,
                color=TEXT if abs(r["gap"]) >= 0.05 else TEXT_SECONDARY,
                fontweight="bold" if abs(r["gap"]) >= 0.05 else "normal")
    ax.set_yticks(y, [f"{SHORT_NAMES[c]}  (n={int(n)})" for c, n in table["support"].items()])
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("F1 sur le test")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=8.5)

    wins = int((table["gap"] >= 0.05).sum())
    losses = int((table["gap"] <= -0.05).sum())
    def plural(n, word):
        return f"{n} {word}{'s' if n > 1 else ''}"
    ax.set_title(f"Face au TF-IDF, le CNN gagne nettement sur {plural(wins, 'catégorie')} "
                 f"et perd sur {plural(losses, 'catégorie')}", pad=22)
    _subtitle(ax, "Écart CNN − TF-IDF au bout des barres (en gras si au moins 0.05) ; "
                  "n = segments du test, Do Not Track (n=5) très instable")
    _save(fig, "04_f1_per_category.png", show)
    return table


# =============================================================================
# ÉTAPE 3 — Enchaînement
# =============================================================================
def main(show=False):
    """Génère les 4 figures de l'étape 3."""
    print(f"Figures dans {STEP_FIGURES_DIR}")
    runs = load_runs()
    plot_grid_search(show)
    plot_learning_curves(runs, show)
    plot_seeds_vs_baselines(runs, show)
    plot_f1_per_category(runs, show)
    if show:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Étape 3 : figures du CNN (Grp 9).")
    parser.add_argument("--show", action="store_true", help="Affiche les figures en plus de les sauvegarder.")
    args = parser.parse_args()
    main(args.show)
