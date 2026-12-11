"""
analysis_bert.py — Étape 4 : figures du fine-tuning et comparaison de toutes les étapes
=======================================================================================

Rôle
----
Transformer les sorties de train_bert.py en figures pour la présentation, et
placer BERT / PrivBERT face à TOUS les modèles des étapes précédentes. Ce script
n'entraîne rien : il relit results/4_transformers/ et results/results.csv.
Chaque figure répond à une question :

    01_lr_grid.png            Quel learning rate pour chaque modèle ?
    02_learning_curves.png    En combien d'epochs le fine-tuning converge-t-il ?
    03_model_ladder.png       Comment chaque étape du projet fait-elle progresser la macro-F1,
                              du Dummy jusqu'à PrivBERT ? (figure de synthèse)
    04_f1_per_category.png    Sur quelles catégories le pré-entraînement aide-t-il le plus ?

Tableau : results/4_transformers/all_models_comparison.csv (tous les modèles, toutes étapes).

Déroulé
-------
    Étape 1 : chargement des résultats (dernière évaluation de chaque modèle et seed)
    Étape 2 : une fonction par figure (01 à 04)
    Étape 3 : enchaînement (main)

Prérequis : train_bert.py, et les étapes 1 à 3 pour la comparaison complète
(les étapes absentes de results.csv sont simplement omises).

Utilisation
-----------
    python analysis_bert.py          # enregistre les figures
    python analysis_bert.py --show   # les affiche aussi

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""

# =============================================================================
# IMPORTS
# =============================================================================
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import bert_config  # noqa: F401  (doit être importé avant les modules de l'étape 0)
from bert_config import OUTPUT_DIR, SEEDS, STEP_FIGURES_DIR, STEP_NAME
from config import CATEGORIES
# Le style des figures est partagé avec l'étape 0 (importer dataset_analysis l'applique)
from dataset_analysis import SHORT_NAMES, TEXT_SECONDARY, _subtitle
from evaluation import apply_thresholds, compute_metrics, load_results

MODEL_COLORS = {"bert": "#2a78d6", "privbert": "#eb6834"}
MODEL_NAMES = {"bert": "BERT base", "privbert": "PrivBERT"}
TFIDF_COLOR = "#6250d6"

# Échelle des modèles de tout le projet : (étape, modèle dans results.csv, nom affiché, famille)
LADDER = [
    ("1_baseline", "dummy_stratified", "Dummy aléatoire stratifié", "Baseline"),
    ("2_topic_features", "nmf20_logreg", "20 thèmes NMF + LogReg", "Non supervisé"),
    ("1_baseline", "tfidf_random_forest", "TF-IDF + Random Forest", "Classique"),
    ("1_baseline", "tfidf_linear_svc", "TF-IDF + LinearSVC", "Classique"),
    ("1_baseline", "tfidf_logreg", "TF-IDF + LogReg", "Classique"),
    ("3_cnn", "cnn_random", "CNN, embeddings aléatoires", "CNN from scratch"),
    ("3_cnn", "cnn_glove_frozen", "CNN, GloVe gelé", "CNN from scratch"),
    ("3_cnn", "cnn_glove_finetune", "CNN, GloVe affiné", "CNN from scratch"),
    (STEP_NAME, "bert", "BERT base (fine-tuné)", "Transformer pré-entraîné"),
    (STEP_NAME, "privbert", "PrivBERT (fine-tuné)", "Transformer pré-entraîné"),
]
FAMILY_COLORS = {"Baseline": "#b5b3ac", "Non supervisé": "#eda100", "Classique": "#6250d6",
                 "CNN from scratch": "#1baf7a", "Transformer pré-entraîné": "#eb6834"}


def _save(fig, name: str, show: bool):
    """Enregistre une figure en PNG (200 dpi) dans figures/4_transformers/."""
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
def latest_scores(split: str = "test") -> pd.DataFrame:
    """
    Dernière évaluation de chaque (étape, modèle, seed) dans results.csv.

    results.csv garde l'historique : si une étape a été relancée, seules les
    lignes les plus récentes de chaque seed comptent.

    Returns:
        pd.DataFrame: une ligne par (étape, modèle, seed).
    """
    df = load_results(split=split)
    return df.sort_values("timestamp").drop_duplicates(["step", "model", "seed"], keep="last")


def best_model(runs: pd.DataFrame) -> str:
    """Modèle à la meilleure macro-F1 de VALIDATION moyenne (le test ne sert pas à choisir)."""
    return runs.groupby("model")["val_macro_f1"].mean().idxmax()


# =============================================================================
# ÉTAPE 2 — Figures
# =============================================================================

# -----------------------------------------------------------------------------
# Figure 01 — Grille de learning rate
# -----------------------------------------------------------------------------
def plot_lr_grid(show=False) -> pd.DataFrame:
    """
    macro-F1 de validation (meilleure epoch, seed 73) selon le learning rate,
    une courbe par modèle ; le point entouré est le learning rate retenu.
    """
    grid = pd.read_csv(OUTPUT_DIR / "grid_results.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, part in grid.groupby("model"):
        part = part.sort_values("lr")
        color = MODEL_COLORS.get(name, TEXT_SECONDARY)
        ax.plot(part["lr"], part["best_val_macro_f1"], color=color, linewidth=2, marker="o", markersize=6,
                label=MODEL_NAMES.get(name, name))
        best = part.loc[part["best_val_macro_f1"].idxmax()]
        ax.scatter(best["lr"], best["best_val_macro_f1"], s=170, facecolors="none", edgecolors=color,
                   linewidths=1.5, zorder=4)
    ax.set_xscale("log")
    ax.set_xticks(sorted(grid["lr"].unique()), [f"{v:g}" for v in sorted(grid["lr"].unique())])
    ax.minorticks_off()
    ax.set_xlabel("learning rate (échelle log)")
    ax.set_ylabel("macro-F1 de validation")
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=grid["model"].nunique(), fontsize=8.5)
    spread = grid.groupby("model")["best_val_macro_f1"].agg(lambda s: s.max() - s.min()).max()
    ax.set_title(f"Le learning rate change la validation de {spread:.3f} de macro-F1 au plus", pad=22)
    _subtitle(ax, f"Seed {SEEDS[0]}, meilleure epoch (early stopping) ; cercle = learning rate retenu")
    _save(fig, "01_lr_grid.png", show)
    return grid


# -----------------------------------------------------------------------------
# Figure 02 — Courbes d'apprentissage
# -----------------------------------------------------------------------------
def plot_learning_curves(runs: pd.DataFrame, show=False) -> pd.DataFrame:
    """
    Deux panneaux pour le run final de la première seed de chaque modèle :
    pertes d'entraînement (pointillés) et de validation (trait plein), puis
    macro-F1 de validation par epoch, avec l'epoch retenue.
    """
    curves = pd.read_csv(OUTPUT_DIR / "training_curves.csv")
    curves = curves[curves["seed"] == SEEDS[0]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    for name, part in curves.groupby("model"):
        color = MODEL_COLORS.get(name, TEXT_SECONDARY)
        ax1.plot(part["epoch"], part["train_loss"], color=color, linestyle="--", linewidth=1.3)
        ax1.plot(part["epoch"], part["val_loss"], color=color, linewidth=2, marker="o", markersize=4,
                 label=MODEL_NAMES.get(name, name))
        ax2.plot(part["epoch"], part["val_macro_f1"], color=color, linewidth=2, marker="o", markersize=4,
                 label=MODEL_NAMES.get(name, name))
        best_epoch = int(runs[(runs["model"] == name) & (runs["seed"] == SEEDS[0])]["best_epoch"].iloc[0])
        ax2.scatter(best_epoch, part.loc[part["epoch"] == best_epoch, "val_macro_f1"].iloc[0], s=150,
                    facecolors="none", edgecolors=color, linewidths=1.5, zorder=4)
    ax1.set_title("Perte (pointillés : train ; trait plein : validation)", fontsize=10.5)
    ax1.set_ylabel("BCE pondérée")
    ax2.set_title("macro-F1 de validation (seuil 0.5) ; cercle = epoch retenue", fontsize=10.5)
    for ax in (ax1, ax2):
        ax.set_xlabel("epoch")
        ax.set_xticks(sorted(curves["epoch"].unique()))
        ax.grid(True)
        ax.set_axisbelow(True)
    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8.5, bbox_to_anchor=(0.5, -0.02))

    epochs = runs.groupby("model")["best_epoch"].mean()
    span = (f"{epochs.min():.0f}" if round(epochs.min()) == round(epochs.max())
            else f"{epochs.min():.0f} à {epochs.max():.0f}")
    _header(fig, f"Le fine-tuning atteint sa meilleure validation en {span} epochs en moyenne",
            f"Run final, seed {SEEDS[0]} ; arrêt après 2 epochs sans progrès de la macro-F1 de validation. "
            "À comparer aux ~20 epochs du CNN (étape 3)")
    fig.tight_layout(rect=(0, 0.07, 1, 0.88))
    _save(fig, "02_learning_curves.png", show)
    return curves


# -----------------------------------------------------------------------------
# Figure 03 — Échelle de tous les modèles du projet
# -----------------------------------------------------------------------------
def plot_model_ladder(show=False) -> pd.DataFrame:
    """
    Une ligne par modèle, des baselines (en haut) aux transformers (en bas) :
    macro-F1 de test de chaque seed (points), moyenne (trait) et étendue.
    Les modèles sans seed multiple (étapes 1 et 2) n'ont qu'un point.
    Couleur = famille de modèles. La ligne pointillée marque la meilleure
    référence classique (TF-IDF + LogReg), retenue sur la validation à l'étape 1.

    Returns:
        pd.DataFrame: moyenne, écart-type et nombre de seeds de chaque modèle (CSV écrit).
    """
    scores = latest_scores("test")
    rows = []
    for step, model, label, family in LADDER:
        part = scores[(scores["step"] == step) & (scores["model"] == model)]
        if part.empty:
            continue                                   # étape pas encore lancée
        rows.append({"step": step, "model": model, "label": label, "family": family,
                     "values": part["macro_f1"].to_list(), "mean": part["macro_f1"].mean(),
                     "std": part["macro_f1"].std() if len(part) > 1 else np.nan, "n_seeds": len(part)})
    table = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(9, 0.9 + 0.5 * len(table)))
    y = np.arange(len(table))[::-1]
    for yi, (_, r) in zip(y, table.iterrows()):
        color = FAMILY_COLORS[r["family"]]
        if r["n_seeds"] > 1:
            ax.plot([min(r["values"]), max(r["values"])], [yi, yi], color=color, linewidth=2, alpha=0.45)
        ax.scatter(r["values"], [yi] * len(r["values"]), s=30, color=color, zorder=3)
        ax.plot([r["mean"]] * 2, [yi - 0.25, yi + 0.25], color=color, linewidth=2.5)
        text = f"{r['mean']:.3f}" + (f" ± {r['std']:.3f}" if r["n_seeds"] > 1 else "")
        # Valeurs alignées dans une colonne à droite (ne chevauchent ni les points ni la référence)
        ax.text(0.99, yi, text, va="center", ha="right", fontsize=8.5, color=TEXT_SECONDARY)
    if "tfidf_logreg" in set(table["model"]):
        ref = table.set_index("model").loc["tfidf_logreg", "mean"]
        ax.axvline(ref, color=FAMILY_COLORS["Classique"], linestyle=":", linewidth=1.2)
    ax.set_yticks(y, table["label"])
    ax.set_xlim(0, 1)
    ax.set_xlabel("macro-F1 sur le test (seuils réglés sur la validation, même split pour tous)")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, label=f)
               for f, c in FAMILY_COLORS.items() if f in set(table["family"])]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=len(handles), fontsize=8)

    best = table.loc[table["mean"].idxmax()]
    ax.set_title(f"Du hasard ({table['mean'].min():.2f}) à {best['label'].split(' (')[0]} "
                 f"({best['mean']:.2f}) : la macro-F1 de chaque étape du projet", pad=22)
    _subtitle(ax, "Points = seeds (CNN et transformers : 3 seeds) ; trait = moyenne ; "
                  "pointillés = TF-IDF + LogReg, référence de l'étape 1")
    _save(fig, "03_model_ladder.png", show)

    out = table.drop(columns="values")
    out.round(4).to_csv(OUTPUT_DIR / "all_models_comparison.csv", index=False)
    return out


# -----------------------------------------------------------------------------
# Figure 04 — F1 par catégorie
# -----------------------------------------------------------------------------
def plot_f1_per_category(runs: pd.DataFrame, show=False) -> pd.DataFrame:
    """
    Barres groupées : F1 de test par catégorie pour chaque transformer (moyenne
    des seeds) et pour TF-IDF + LogReg (étape 1).
    """
    series = {}
    for name in runs["model"].unique():
        per_seed = []
        for seed in sorted(runs[runs["model"] == name]["seed"]):
            pred = np.load(OUTPUT_DIR / "predictions" / f"{name}_seed{seed}.npz")
            m = compute_metrics(pred["Y_test"], apply_thresholds(pred["P_test"], pred["thresholds"]))
            per_seed.append([m[f"f1_{c}"] for c in CATEGORIES])
        series[name] = np.mean(per_seed, axis=0)
        support = [m[f"support_{c}"] for c in CATEGORIES]
    tfidf = latest_scores("test")
    tfidf = tfidf[(tfidf["step"] == "1_baseline") & (tfidf["model"] == "tfidf_logreg")]
    if not tfidf.empty:
        series["tfidf_logreg"] = np.array([tfidf.iloc[-1][f"f1_{c}"] for c in CATEGORIES])
    table = pd.DataFrame(series, index=CATEGORIES)
    table["support"] = support
    table.round(4).to_csv(OUTPUT_DIR / "f1_per_category.csv")
    table = table.sort_values("support")

    names = [n for n in ("tfidf_logreg", "bert", "privbert") if n in table] + \
            [n for n in series if n not in ("tfidf_logreg", "bert", "privbert")]
    colors = {"tfidf_logreg": TFIDF_COLOR, **MODEL_COLORS}
    labels = {"tfidf_logreg": "TF-IDF + LogReg (étape 1)", **MODEL_NAMES}
    y = np.arange(len(table))
    h = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(9, 7))
    for k, name in enumerate(names):
        ax.barh(y + (len(names) / 2 - k - 0.5) * h, table[name], height=h * 0.9,
                color=colors.get(name, TEXT_SECONDARY), label=labels.get(name, name))
    ax.set_yticks(y, [f"{SHORT_NAMES[c]}  (n={int(n)})" for c, n in table["support"].items()])
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 sur le test (transformers : moyenne des seeds)")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=len(names), fontsize=8.5)

    best = best_model(runs)
    if "tfidf_logreg" in table:
        gain = (table[best] - table["tfidf_logreg"]).sort_values()
        name = MODEL_NAMES.get(best, best)
        if gain.iloc[-1] > 0:
            title = (f"Face au TF-IDF, {name} gagne le plus sur {SHORT_NAMES[gain.index[-1]]} "
                     f"({gain.iloc[-1]:+.2f})")
            sub = f"Plus fort recul : {SHORT_NAMES[gain.index[0]]} ({gain.iloc[0]:+.2f})"
        else:
            title = f"{name} reste sous le TF-IDF sur toutes les catégories"
            sub = (f"Plus petit écart : {SHORT_NAMES[gain.index[-1]]} ({gain.iloc[-1]:+.2f}) ; "
                   f"plus grand : {SHORT_NAMES[gain.index[0]]} ({gain.iloc[0]:+.2f})")
        sub += ". n = segments du test ; Do Not Track (n=5) très instable"
    else:
        title, sub = "F1 par catégorie des transformers", "n = segments du test"
    ax.set_title(title, pad=22)
    _subtitle(ax, sub)
    _save(fig, "04_f1_per_category.png", show)
    return table


# =============================================================================
# ÉTAPE 3 — Enchaînement
# =============================================================================
def main(show=False):
    """Génère les 4 figures de l'étape 4."""
    print(f"Figures dans {STEP_FIGURES_DIR}")
    runs = pd.read_csv(OUTPUT_DIR / "final_runs.csv")
    plot_lr_grid(show)
    plot_learning_curves(runs, show)
    plot_model_ladder(show)
    plot_f1_per_category(runs, show)
    if show:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Étape 4 : figures BERT / PrivBERT (Grp 9).")
    parser.add_argument("--show", action="store_true", help="Affiche les figures en plus de les sauvegarder.")
    args = parser.parse_args()
    main(args.show)
