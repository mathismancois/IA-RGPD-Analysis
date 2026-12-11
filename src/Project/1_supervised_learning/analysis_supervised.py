"""
analysis_supervised.py — Étape 1 : figures et analyse des résultats supervisés
==============================================================================

Rôle
----
Transformer les sorties de train_supervised.py en figures et tableaux pour la
présentation. Ce script n'entraîne rien : il relit les fichiers de résultats.
Chaque figure répond à une question :

    01_model_comparison.png    Quel modèle est le meilleur, et de combien bat-il les Dummy ?
    02_f1_per_category.png     Quelles catégories sont faciles, lesquelles sont difficiles ?
    03_hyperparameters.png     Comment la macro-F1 varie avec C / class_weight ?
                               Le modèle sur-apprend-il (score train >> score validation croisée) ?
    04_ablation.png            Que rapportent class_weight et le réglage des seuils, séparément ?
    05_top_ngrams.png          Sur quels mots la LogReg s'appuie-t-elle pour chaque catégorie ?
    06_error_confusion.png     Quand le meilleur modèle rate une catégorie, que prédit-il à la place ?

Tableaux (dans results/1_supervised/) :
    model_comparison.csv       macro/micro-F1 de chaque modèle (CV, val, test)
    top_ngrams.csv             15 n-grammes les plus discriminants par catégorie
    errors_per_category.csv    faux positifs / faux négatifs par catégorie (meilleur modèle, test)
    errors_examples.csv        exemples d'erreurs avec le texte du segment

Choix du « meilleur modèle » : sur la VALIDATION (macro-F1), jamais sur le test.

Déroulé
-------
    Étape 1 : chargement des résultats
    Étape 2 : une fonction par figure (01 à 06)
    Étape 3 : enchaînement (main)

Prérequis : train_supervised.py.

Utilisation
-----------
    python analysis_supervised.py          # enregistre figures et tableaux
    python analysis_supervised.py --show   # les affiche aussi

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""

# =============================================================================
# IMPORTS
# =============================================================================
import argparse
import json
import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import supervised_config  # noqa: F401  (doit être importé avant les modules de l'étape 0)
from config import CATEGORIES
# Le style des figures est partagé avec l'étape 0 (importer dataset_analysis l'applique)
from dataset_analysis import (BLUE, GRID, SEQUENTIAL, SHORT_NAMES, SURFACE, TEXT,
                              TEXT_SECONDARY, _subtitle)
from evaluation import apply_thresholds, load_results
from models import MODELS
from supervised_config import (ABLATION_STEP_NAME, CV_DIR, MODELS_DIR, OUTPUT_DIR,
                               PREDICTIONS_DIR, STEP_FIGURES_DIR, STEP_NAME)
from train_test_policies_splitting import load_split

# Couleurs : une par modèle (toujours la même d'une figure à l'autre),
# gris neutre pour les baselines Dummy (références, pas des modèles)
MODEL_COLORS = {"logreg": "#2a78d6", "linear_svc": "#eb6834", "random_forest": "#1baf7a"}
DUMMY_COLOR = "#b5b3ac"
NAMES = {
    "dummy_most_frequent": "Dummy (classe majoritaire)",
    "dummy_stratified": "Dummy (aléatoire stratifié)",
    **{spec.result_name: spec.label for spec in MODELS.values()},
}


def _save(fig, name: str, show: bool):
    """Enregistre une figure en PNG (200 dpi) dans figures/1_supervised/."""
    STEP_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(STEP_FIGURES_DIR / name, dpi=200, bbox_inches="tight")
    print(f"    -> {name}")
    if not show:
        plt.close(fig)


# =============================================================================
# ÉTAPE 1 — Chargement des résultats
# =============================================================================
def latest_results(step: str) -> pd.DataFrame:
    """
    Dernière évaluation de chaque (modèle, ensemble) pour une étape.

    results.csv garde l'historique (chaque exécution ajoute des lignes) : on ne
    garde que la plus récente pour chaque modèle et chaque ensemble.

    Args:
        step: nom de l'étape dans results.csv (ex. "1_baseline").

    Returns:
        pd.DataFrame: une ligne par (modèle, ensemble).
    """
    df = load_results(step=step)
    return df.sort_values("timestamp").drop_duplicates(["model", "split"], keep="last")


def load_summary() -> dict:
    """Résumé écrit par train_supervised.py (meilleurs hyperparamètres, scores)."""
    return json.loads((OUTPUT_DIR / "summary.json").read_text(encoding="utf-8"))


def best_model_name(summary: dict) -> str:
    """Modèle avec la meilleure macro-F1 sur la VALIDATION (le test ne sert pas à choisir)."""
    return max(summary, key=lambda m: summary[m]["val_macro_f1"])


# =============================================================================
# ÉTAPE 2 — Figures
# =============================================================================

# -----------------------------------------------------------------------------
# Figure 01 — Comparaison des modèles (test)
# -----------------------------------------------------------------------------
def plot_model_comparison(results: pd.DataFrame, summary: dict, show=False) -> pd.DataFrame:
    """
    Barres horizontales : macro-F1 et micro-F1 de chaque modèle sur le test,
    baselines Dummy comprises. Écrit aussi model_comparison.csv (CV, val, test).

    Args:
        results: dernières lignes "1_baseline" de results.csv.
        summary: résumé de train_supervised.py.
        show: afficher la figure.

    Returns:
        pd.DataFrame: tableau de comparaison.
    """
    # --- Tableau : une ligne par modèle, colonnes val / test ------------------
    table = results.pivot_table(index="model", columns="split", values=["macro_f1", "micro_f1"])
    table.columns = [f"{split}_{metric}" for metric, split in table.columns]
    table["cv_macro_f1"] = [summary.get(m.replace("tfidf_", ""), {}).get("cv_macro_f1", np.nan)
                            for m in table.index]
    table = table.sort_values("test_macro_f1")
    table.round(4).to_csv(OUTPUT_DIR / "model_comparison.csv")

    # --- Figure ---------------------------------------------------------------
    y = np.arange(len(table))
    h = 0.36
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for offset, metric, color, label in ((h / 2, "test_macro_f1", BLUE, "macro-F1 (métrique principale)"),
                                         (-h / 2, "test_micro_f1", "#eb6834", "micro-F1")):
        ax.barh(y + offset, table[metric], height=h * 0.9, color=color, label=label)
        for yi, v in zip(y, table[metric]):
            ax.text(v + 0.01, yi + offset, f"{v:.2f}", va="center", fontsize=8.5, color=TEXT_SECONDARY)

    ax.set_yticks(y, [NAMES.get(m, m) for m in table.index])
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 sur le test (23 politiques, 898 segments)")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.legend(loc="lower right")

    best = best_model_name(summary)
    best_test = summary[best]["test_macro_f1"]
    dummy = table.loc["dummy_stratified", "test_macro_f1"]
    ax.set_title(f"Les modèles TF-IDF atteignent {table['test_macro_f1'].max():.2f} de macro-F1, "
                 f"contre {dummy:.2f} au hasard", pad=22)
    _subtitle(ax, f"Modèle retenu sur la validation : {MODELS[best].label} "
                  f"({best_test:.3f} de macro-F1 sur le test)")
    _save(fig, "01_model_comparison.png", show)
    return table


# -----------------------------------------------------------------------------
# Figure 02 — F1 par catégorie
# -----------------------------------------------------------------------------
def plot_f1_per_category(results: pd.DataFrame, show=False) -> pd.DataFrame:
    """
    Barres groupées : F1 de chaque catégorie sur le test, pour chaque modèle,
    avec la baseline aléatoire stratifiée comme référence (en gris).
    Catégories triées de la plus fréquente (en haut) à la plus rare (en bas).

    Args:
        results: dernières lignes "1_baseline" de results.csv.
        show: afficher la figure.

    Returns:
        pd.DataFrame: F1 par catégorie (lignes) et par modèle (colonnes).
    """
    test = results[results["split"] == "test"].set_index("model")
    models = ["dummy_stratified"] + [s.result_name for s in MODELS.values() if s.result_name in test.index]
    f1 = pd.DataFrame({m: [test.loc[m, f"f1_{c}"] for c in CATEGORIES] for m in models}, index=CATEGORIES)
    support = pd.Series([test.iloc[0][f"support_{c}"] for c in CATEGORIES], index=CATEGORIES)
    f1 = f1.loc[support.sort_values().index]        # le plus fréquent en haut de la figure

    y = np.arange(len(f1))
    h = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(9, 7.5))
    for k, m in enumerate(models):
        color = DUMMY_COLOR if m.startswith("dummy") else MODEL_COLORS[m.replace("tfidf_", "")]
        ax.barh(y + (len(models) / 2 - k - 0.5) * h, f1[m], height=h * 0.9, color=color,
                label=NAMES.get(m, m))

    ax.set_yticks(y, [f"{SHORT_NAMES[c]}  (n={support[c]})" for c in f1.index])
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 sur le test")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=4, fontsize=8.5)

    # Catégories les plus difficiles = plus faible F1 moyenne sur les trois modèles
    mean_f1 = f1.drop(columns="dummy_stratified").mean(axis=1).sort_values()
    hard1, hard2 = mean_f1.index[:2]
    ax.set_title(f"{SHORT_NAMES[hard1]} et {SHORT_NAMES[hard2]} sont les catégories les plus difficiles", pad=22)
    rare = support.idxmin()
    _subtitle(ax, f"F1 moyenne des 3 modèles : {mean_f1[hard1]:.2f} et {mean_f1[hard2]:.2f}. "
                  f"n = segments du test ; {SHORT_NAMES[rare]} (n={support[rare]}) : F1 très instable")
    _save(fig, "02_f1_per_category.png", show)
    return f1


# -----------------------------------------------------------------------------
# Figure 03 — Effet des hyperparamètres (validation croisée)
# -----------------------------------------------------------------------------
def plot_hyperparameters(summary: dict, show=False):
    """
    Un panneau par modèle : macro-F1 de validation croisée (trait plein) et
    d'entraînement (pointillés) selon l'hyperparamètre principal (C, ou
    min_samples_leaf pour le Random Forest), une couleur par class_weight.
    Les réglages TF-IDF sont fixés à ceux du meilleur modèle.

    Un grand écart entre pointillés (train) et trait plein (CV) = sur-apprentissage :
    le modèle apprend le train « par cœur » mieux qu'il ne généralise.

    Args:
        summary: résumé de train_supervised.py.
        show: afficher la figure.
    """
    names = [n for n in MODELS if (CV_DIR / f"{n}.csv").exists()]
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4), sharey=True, squeeze=False)
    cw_colors = ["#2a78d6", "#eb6834"]

    for ax, name in zip(axes[0], names):
        spec = MODELS[name]
        cv = pd.read_csv(CV_DIR / f"{name}.csv")
        best = summary[name]["best_params"]

        # Réglages TF-IDF fixés à ceux du meilleur modèle
        for p in ("tfidf__ngram_range", "tfidf__min_df"):
            cv = cv[cv[f"param_{p}"].astype(str) == best[p]]

        x_param = "clf__estimator__C" if "clf__estimator__C" in spec.param_grid else "clf__min_samples_leaf"
        cw_col = f"param_{spec.class_weight_param}"
        cv[cw_col] = cv[cw_col].fillna("None").astype(str)
        for color, (cw, part) in zip(cw_colors, cv.groupby(cw_col)):
            part = part.sort_values(f"param_{x_param}")
            x = part[f"param_{x_param}"].astype(float)
            cw = "None" if cw == "None" else "rééquilibré"     # "balanced" ou "balanced_subsample"
            ax.plot(x, part["mean_test_score"], color=color, linewidth=2, marker="o", markersize=5,
                    label=f"class_weight={cw} (CV)")
            ax.fill_between(x, part["mean_test_score"] - part["std_test_score"],
                            part["mean_test_score"] + part["std_test_score"], color=color, alpha=0.12,
                            linewidth=0)
            ax.plot(x, part["mean_train_score"], color=color, linewidth=1.2, linestyle="--",
                    label=f"class_weight={cw} (train)")

        if x_param == "clf__estimator__C":
            ax.set_xscale("log")
            ax.set_xlabel("C (régularisation : petit = plus simple)")
        else:
            ax.set_xticks(sorted(cv[f"param_{x_param}"].astype(int).unique()))
            ax.set_xlabel("min_samples_leaf")
        ax.set_title(spec.label, fontsize=10.5)
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.text(0.02, 0.03, f"TF-IDF {best['tfidf__ngram_range']}, min_df={best['tfidf__min_df']}",
                transform=ax.transAxes, fontsize=8, color=TEXT_SECONDARY)
        if name != "random_forest":
            continue
        # La recherche note les modèles au seuil 0.5 ; les probabilités de la forêt restent
        # basses pour les catégories rares, d'où un score CV faible avant réglage des seuils
        ax.text(0.02, 0.10, "score au seuil 0.5 : la forêt est\npénalisée avant réglage des seuils",
                transform=ax.transAxes, fontsize=8, color=TEXT_SECONDARY)

    axes[0][0].set_ylabel("macro-F1")
    axes[0][0].set_ylim(0, 1.02)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Le score d'entraînement (pointillés) dépasse nettement la validation croisée : "
                 "les modèles sur-apprennent", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.01, 0.905, "Validation croisée 5 folds par politique sur le train ; "
             "bande = ± 1 écart-type entre folds", fontsize=9.5, color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.06, 1, 0.9))
    _save(fig, "03_hyperparameters.png", show)


# -----------------------------------------------------------------------------
# Figure 04 — Ablation : class_weight et seuils
# -----------------------------------------------------------------------------
def plot_ablation(show=False) -> pd.DataFrame:
    """
    Deux panneaux (validation, test) : macro-F1 des 4 variantes de chaque modèle
        class_weight None / rééquilibré  x  seuils 0.5 / réglés sur la validation.

    Comparer les deux panneaux montre si le gain obtenu sur la validation se
    retrouve sur le test. Les seuils étant RÉGLÉS sur la validation, leur gain y
    est forcément optimiste ; le test dit ce qu'il en reste.

    Args:
        show: afficher la figure.

    Returns:
        pd.DataFrame: tableau de l'ablation (ablation.csv).
    """
    abl = pd.read_csv(OUTPUT_DIR / "ablation.csv", keep_default_na=False)
    abl["variant"] = ("class_weight " + abl["class_weight"].where(abl["class_weight"] == "None", "rééquilibré")
                      + ", seuils " + abl["thresholds"].map({"0.5": "0.5", "tuned": "réglés"}))
    variants = list(dict.fromkeys(abl["variant"]))   # ordre d'apparition
    colors = ["#9ec5f4", "#2a78d6", "#f5b896", "#eb6834"]   # clair = seuils 0.5, foncé = seuils réglés
    models = list(dict.fromkeys(abl["model"]))

    fig, axes = plt.subplots(1, 2, figsize=(11, 0.9 + 1.1 * len(models)), sharey=True)
    y = np.arange(len(models))
    h = 0.8 / len(variants)
    for ax, split in zip(axes, ("val", "test")):
        for k, (variant, color) in enumerate(zip(variants, colors)):
            part = abl[abl["variant"] == variant].set_index("model").loc[models]
            values = part[f"{split}_macro_f1"]
            ax.barh(y + (len(variants) / 2 - k - 0.5) * h, values, height=h * 0.9, color=color, label=variant)
            for yi, v in zip(y + (len(variants) / 2 - k - 0.5) * h, values):
                ax.text(v + 0.008, yi, f"{v:.2f}", va="center", fontsize=7.5, color=TEXT_SECONDARY)
        ax.set_xlim(0, 1)
        ax.set_title("Validation (où les seuils sont réglés)" if split == "val" else "Test",
                     fontsize=10.5)
        ax.set_xlabel("macro-F1")
        ax.grid(axis="x")
        ax.set_axisbelow(True)
    axes[0].set_yticks(y, [MODELS[m].label for m in models])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, -0.01))

    fig.suptitle("Rééquilibrer (class_weight ou seuils) est indispensable ; "
                 "combiner les deux n'apporte rien de plus sur le test",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.01, 0.905,
             "Mêmes hyperparamètres que le meilleur modèle ; seuls class_weight et les seuils varient. "
             "Clair = seuils 0.5, foncé = seuils réglés sur la validation",
             fontsize=9.5, color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.07, 1, 0.89))
    _save(fig, "04_ablation.png", show)
    return abl


# -----------------------------------------------------------------------------
# Figure 05 — N-grammes les plus discriminants (LogReg)
# -----------------------------------------------------------------------------
def plot_top_ngrams(n_top=8, show=False) -> pd.DataFrame:
    """
    Pour chaque catégorie, les n-grammes au plus grand coefficient positif dans
    la LogReg : leur présence pousse le plus le modèle à prédire la catégorie.
    Permet de vérifier que le modèle s'appuie sur des mots qui ont du sens
    (« retain » pour Data Retention) et pas sur des artefacts (noms de sites).

    Args:
        n_top: nombre de n-grammes par catégorie sur la figure (15 dans le CSV).
        show: afficher la figure.

    Returns:
        pd.DataFrame: top 15 n-grammes par catégorie avec leur coefficient.
    """
    model = joblib.load(MODELS_DIR / "logreg.joblib")
    words = model.named_steps["tfidf"].get_feature_names_out()
    estimators = model.named_steps["clf"].estimators_    # une LogReg par catégorie, dans l'ordre de CATEGORIES

    rows = []
    fig, axes = plt.subplots(2, 5, figsize=(16, 6.5))
    for k, (cat, ax) in enumerate(zip(CATEGORIES, axes.flat)):
        coef = estimators[k].coef_[0]
        top = np.argsort(coef)[::-1][:15]
        rows += [{"category": cat, "rank": r + 1, "ngram": words[i], "coefficient": coef[i]}
                 for r, i in enumerate(top)]

        shown = top[:n_top][::-1]                    # le plus fort en haut
        ax.barh(range(n_top), coef[shown], height=0.7, color=BLUE)
        ax.set_yticks(range(n_top), [words[i] for i in shown], fontsize=8.5)
        ax.set_title(SHORT_NAMES[cat], fontsize=9.5)
        ax.tick_params(axis="x", labelsize=7.5)
        ax.grid(axis="x")
        ax.set_axisbelow(True)

    fig.suptitle("La plupart des mots qui déclenchent chaque catégorie correspondent à son sens juridique",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.01, 0.925, "Coefficients positifs les plus élevés de la LogReg (TF-IDF), par catégorie",
             fontsize=9.5, color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    _save(fig, "05_top_ngrams.png", show)

    table = pd.DataFrame(rows)
    table.round(4).to_csv(OUTPUT_DIR / "top_ngrams.csv", index=False)
    return table


# -----------------------------------------------------------------------------
# Figure 06 — Analyse d'erreurs du meilleur modèle
# -----------------------------------------------------------------------------
def error_analysis(summary: dict, n_examples=5, show=False) -> pd.DataFrame:
    """
    Analyse les erreurs du meilleur modèle (choisi sur la validation) sur le test.

    Étapes :
        6.1 prédictions 0/1 du test avec les seuils réglés sur la validation ;
        6.2 faux positifs (FP : prédit à tort) et faux négatifs (FN : raté) par catégorie ;
        6.3 « confusions » : pour chaque segment, une catégorie ratée (ligne) et une
            catégorie prédite à tort (colonne) en même temps -> le modèle a
            probablement pris l'une pour l'autre ;
        6.4 exemples concrets : FN au score le plus bas, FP au score le plus haut,
            avec le texte du segment (pour la présentation et la discussion).

    Args:
        summary: résumé de train_supervised.py.
        n_examples: nombre d'exemples par catégorie et par type d'erreur.
        show: afficher la figure.

    Returns:
        pd.DataFrame: exemples d'erreurs.
    """
    name = best_model_name(summary)
    pred = np.load(PREDICTIONS_DIR / f"{name}.npz")
    P, Y, thresholds = pred["P_test"], pred["Y_test"], pred["thresholds"]

    # 6.1 Prédictions finales
    Y_hat = apply_thresholds(P, thresholds)

    # 6.2 FP / FN par catégorie
    fn = (Y == 1) & (Y_hat == 0)
    fp = (Y == 0) & (Y_hat == 1)
    per_cat = pd.DataFrame({"support": Y.sum(0), "predicted": Y_hat.sum(0),
                            "false_negatives": fn.sum(0), "false_positives": fp.sum(0),
                            "threshold": thresholds}, index=CATEGORIES)
    per_cat.to_csv(OUTPUT_DIR / "errors_per_category.csv")

    # 6.3 Matrice de confusion entre catégories : conf[a, b] = segments où a est raté ET b prédit à tort
    conf = fn.T.astype(int) @ fp.astype(int)
    np.fill_diagonal(conf, 0)
    order = np.argsort(-Y.sum(0))
    conf_o = conf[np.ix_(order, order)].astype(float)
    names = [SHORT_NAMES[CATEGORIES[i]] for i in order]

    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue_seq", SEQUENTIAL)
    masked = np.where(np.eye(len(names), dtype=bool), np.nan, conf_o)
    cmap.set_bad(GRID)
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(masked, cmap=cmap, vmin=0, vmax=max(1, np.nanmax(masked)))
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j and conf_o[i, j] > 0:
                ax.text(j, i, f"{conf_o[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color=SURFACE if conf_o[i, j] > np.nanmax(masked) * 0.55 else TEXT)
    ax.set_xticks(range(len(names)), names, rotation=40, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("... et cette catégorie prédite à tort sur le même segment")
    ax.set_ylabel("Catégorie ratée ...")
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("Nombre de segments du test", color=TEXT_SECONDARY)
    cbar.outline.set_visible(False)
    i, j = np.unravel_index(np.argmax(conf_o), conf_o.shape)
    k_other = CATEGORIES.index("Other")
    share_other = (conf[k_other, :].sum() + conf[:, k_other].sum()) / max(1, conf.sum())
    ax.set_title(f"La catégorie fourre-tout « Other » est impliquée dans {share_other:.0%} des confusions",
                 pad=22)
    _subtitle(ax, f"{MODELS[name].label}, test. Plus fréquent : « {names[i]} » ratée et "
                  f"« {names[j]} » prédite à tort ({conf_o[i, j]:.0f} segments)")
    _save(fig, "06_error_confusion.png", show)

    # 6.4 Exemples d'erreurs avec le texte
    _, _, test = load_split()
    ids = pred["test_ids"]
    assert (test["policy"].to_numpy() == ids[:, 0]).all(), "Ordre des segments différent du split"

    def labels_of(row):
        return " | ".join(c for c, v in zip(CATEGORIES, row) if v)

    examples = []
    for k, cat in enumerate(CATEGORIES):
        fn_idx = np.where(fn[:, k])[0]
        fp_idx = np.where(fp[:, k])[0]
        # FN les plus « sûrs » de leur erreur = score le plus bas ; FP = score le plus haut
        for kind, idx in (("faux négatif", fn_idx[np.argsort(P[fn_idx, k])][:n_examples]),
                          ("faux positif", fp_idx[np.argsort(-P[fp_idx, k])][:n_examples])):
            for i in idx:
                examples.append({
                    "category": cat, "error_type": kind, "score": round(float(P[i, k]), 3),
                    "threshold": float(thresholds[k]), "true_labels": labels_of(Y[i]),
                    "predicted_labels": labels_of(Y_hat[i]), "policy": test.loc[i, "policy"],
                    "segment_id": int(test.loc[i, "segment_id"]), "text": test.loc[i, "text"],
                })
    examples = pd.DataFrame(examples)
    examples.to_csv(OUTPUT_DIR / "errors_examples.csv", index=False)
    print(f"    -> errors_per_category.csv, errors_examples.csv ({len(examples)} exemples)")
    return examples


# =============================================================================
# ÉTAPE 3 — Enchaînement
# =============================================================================
def main(show=False):
    """Génère les 6 figures et les tableaux de l'étape 1."""
    print(f"Figures dans {STEP_FIGURES_DIR}")
    results = latest_results(STEP_NAME)
    summary = load_summary()

    plot_model_comparison(results, summary, show)
    plot_f1_per_category(results, show)
    plot_hyperparameters(summary, show)
    if (OUTPUT_DIR / "ablation.csv").exists():
        plot_ablation(show)
    else:
        print(f"[!] ablation.csv absent (train_supervised.py lancé avec --skip_ablation) : "
              f"figure 04 ignorée. Lignes '{ABLATION_STEP_NAME}' absentes de results.csv")
    if (MODELS_DIR / "logreg.joblib").exists():
        plot_top_ngrams(show=show)
    else:
        print("[!] modèle LogReg absent : figure 05 ignorée")
    error_analysis(summary, show=show)

    if show:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Étape 1 : figures et analyse (Grp 9).")
    parser.add_argument("--show", action="store_true", help="Affiche les figures en plus de les sauvegarder.")
    args = parser.parse_args()
    main(args.show)
