"""
analysis_llm.py — Étape 5 : figures du LLM et comparaison finale de tous les modèles
====================================================================================

Rôle
----
Transformer les sorties de run_llm.py en figures, et produire la comparaison
FINALE du projet : tous les modèles, du Dummy au LLM, sur le même test.
Ce script n'appelle pas le LLM : il relit results/5_llm/ et results/results.csv.
Chaque figure répond à une question :

    01_prompt_and_k.png        Le contenu du prompt (définitions, exemples) change-t-il le résultat ?
                               Combien d'exemples faut-il ?
    02_invalid_and_cost.png    Le LLM respecte-t-il le format demandé ? Combien de temps par segment ?
    03_f1_per_category.png     Sur quelles catégories le LLM sans entraînement rivalise-t-il
                               avec les modèles entraînés ?
    04_final_comparison.png    Synthèse du projet : macro-F1 de test de chaque approche.

Tableaux (results/5_llm/) :
    final_comparison.csv       tous les modèles, moyenne ± écart-type sur le test
    llm_errors_examples.csv    erreurs du meilleur LLM avec le texte du segment et la réponse brute

Choix de la configuration « retenue » : meilleure macro-F1 sur la VALIDATION.

Déroulé
-------
    Étape 1 : chargement des résultats
    Étape 2 : une fonction par figure (01 à 04) et le tableau d'erreurs
    Étape 3 : enchaînement (main)

Utilisation
-----------
    python analysis_llm.py          # enregistre les figures
    python analysis_llm.py --show   # les affiche aussi

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""

# =============================================================================
# IMPORTS
# =============================================================================
import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import llm_config  # noqa: F401  (doit être importé avant les modules de l'étape 0)
from config import CATEGORIES
# Le style des figures est partagé avec l'étape 0 (importer dataset_analysis l'applique)
from dataset_analysis import SHORT_NAMES, TEXT_SECONDARY, _subtitle
from evaluation import load_results
from llm_config import CONFIGS, MODEL_SHORT, OUTPUT_DIR, STEP_FIGURES_DIR, STEP_NAME
from prompts import parse_response
from train_test_policies_splitting import load_split

LLM_COLOR = "#e34948"
TFIDF_COLOR = "#6250d6"
TRANSFORMER_COLOR = "#eb6834"
CONFIG_NAMES = {"zs_names": "Zero-shot, noms seuls", "zs_definitions": "Zero-shot, définitions",
                "fs_k1": "Few-shot, 1 ex./catégorie", "fs_k3": "Few-shot, 3 ex./catégorie",
                "fs_k5": "Few-shot, 5 ex./catégorie"}

# Échelle de tous les modèles du projet : (étape, modèle dans results.csv, nom affiché, famille)
LADDER = [
    ("1_baseline", "dummy_stratified", "Dummy aléatoire stratifié", "Baseline"),
    ("2_topic_features", "nmf20_logreg", "20 thèmes NMF + LogReg", "Non supervisé"),
    ("1_baseline", "tfidf_random_forest", "TF-IDF + Random Forest", "Classique"),
    ("1_baseline", "tfidf_linear_svc", "TF-IDF + LinearSVC", "Classique"),
    ("1_baseline", "tfidf_logreg", "TF-IDF + LogReg", "Classique"),
    ("3_cnn", "cnn_random", "CNN, embeddings aléatoires", "CNN from scratch"),
    ("3_cnn", "cnn_glove_frozen", "CNN, GloVe gelé", "CNN from scratch"),
    ("3_cnn", "cnn_glove_finetune", "CNN, GloVe affiné", "CNN from scratch"),
    ("4_transformers", "bert", "BERT base (fine-tuné)", "Transformer fine-tuné"),
    ("4_transformers", "privbert", "PrivBERT (fine-tuné)", "Transformer fine-tuné"),
]
FAMILY_COLORS = {"Baseline": "#b5b3ac", "Non supervisé": "#eda100", "Classique": TFIDF_COLOR,
                 "CNN from scratch": "#1baf7a", "Transformer fine-tuné": TRANSFORMER_COLOR,
                 "LLM sans entraînement": LLM_COLOR}


def _save(fig, name: str, show: bool):
    """Enregistre une figure en PNG (200 dpi) dans figures/5_llm/."""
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
def load_summary() -> pd.DataFrame:
    """Résumé de run_llm.py : une ligne par (configuration, ensemble)."""
    return pd.read_csv(OUTPUT_DIR / "llm_summary.csv")


def best_config(summary: pd.DataFrame, among=None) -> str:
    """Configuration à la meilleure macro-F1 de VALIDATION (parmi `among` si donné)."""
    val = summary[summary["split"] == "val"]
    if among is not None:
        val = val[val["config"].isin(among)]
    return val.loc[val["macro_f1"].idxmax(), "config"]


def latest_scores(split: str = "test") -> pd.DataFrame:
    """Dernière évaluation de chaque (étape, modèle, seed) dans results.csv."""
    df = load_results(split=split)
    return df.sort_values("timestamp").drop_duplicates(["step", "model", "seed"], keep="last")


def reference(step: str, model: str, split: str = "test"):
    """Macro-F1 moyenne (sur les seeds) d'un modèle des étapes précédentes, ou None s'il est absent."""
    scores = latest_scores(split)
    part = scores[(scores["step"] == step) & (scores["model"] == model)]
    return None if part.empty else float(part["macro_f1"].mean())


def best_transformer(split: str = "test"):
    """Meilleur transformer fine-tuné de l'étape 4 (choisi sur la validation) : (nom, macro-F1 test) ou None."""
    val = latest_scores("val")
    val = val[val["step"] == "4_transformers"]
    if val.empty:
        return None
    name = val.groupby("model")["macro_f1"].mean().idxmax()
    return name, reference("4_transformers", name, split)


# =============================================================================
# ÉTAPE 2 — Figures
# =============================================================================

# -----------------------------------------------------------------------------
# Figure 01 — Effet du prompt et du nombre d'exemples
# -----------------------------------------------------------------------------
def plot_prompt_and_k(summary: pd.DataFrame, show=False):
    """
    macro-F1 selon le nombre d'exemples par catégorie (0 = zero-shot avec définitions),
    sur la validation (pointillés) et le test (trait plein). Le losange à k = 0 est le
    zero-shot avec les seuls noms des catégories. Lignes horizontales : TF-IDF + LogReg
    et meilleur transformer (test), pour situer le LLM face aux modèles entraînés.
    """
    fig, ax = plt.subplots(figsize=(8, 4.5))
    defs = summary[summary["prompt"] == "definitions"]
    for split, style in (("val", "--"), ("test", "-")):
        part = defs[defs["split"] == split].sort_values("k")
        ax.plot(part["k"], part["macro_f1"], color=LLM_COLOR, linestyle=style, linewidth=2, marker="o",
                markersize=6, label=f"définitions + k exemples ({'validation' if split == 'val' else 'test'})")
        names = summary[(summary["prompt"] == "names") & (summary["split"] == split)]
        if not names.empty:
            ax.scatter(0, names["macro_f1"].iloc[0], marker="D", s=60, color=LLM_COLOR,
                       facecolors="none" if split == "val" else LLM_COLOR, linewidths=1.5, zorder=4,
                       label=f"noms seuls ({'validation' if split == 'val' else 'test'})")

    refs = [(reference("1_baseline", "tfidf_logreg"), TFIDF_COLOR, "TF-IDF + LogReg (test)")]
    bt = best_transformer()
    if bt:
        refs.append((bt[1], TRANSFORMER_COLOR, f"{'PrivBERT' if bt[0] == 'privbert' else 'BERT'} fine-tuné (test)"))
    for value, color, label in refs:
        if value is not None:
            ax.axhline(value, color=color, linestyle=":", linewidth=1.5)
            ax.text(summary["k"].max(), value + 0.008, label, ha="right", fontsize=8, color=color)

    ax.set_xticks(sorted(summary["k"].unique()))
    ax.set_xlabel("exemples annotés par catégorie dans le prompt (0 = zero-shot)")
    ax.set_ylabel("macro-F1")
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8)

    test = summary[summary["split"] == "test"].set_index("config")["macro_f1"]
    zs = test.get("zs_definitions", np.nan)
    best = best_config(summary)
    gain = test.get(best, np.nan) - zs
    ax.set_title(f"Les exemples font passer le LLM de {zs:.2f} à {test.get(best, np.nan):.2f} de macro-F1 "
                 f"({gain:+.2f})" if best.startswith("fs") else
                 f"Les exemples n'améliorent pas le zero-shot ({zs:.2f})", pad=22)
    _subtitle(ax, f"Configuration retenue sur la validation : {CONFIG_NAMES[best]}. "
                  f"Total d'exemples dans le prompt = 10 x k")
    _save(fig, "01_prompt_and_k.png", show)


# -----------------------------------------------------------------------------
# Figure 02 — Réponses invalides et coût
# -----------------------------------------------------------------------------
def plot_invalid_and_cost(summary: pd.DataFrame, show=False):
    """
    Deux panneaux sur le test, une barre par configuration :
        1. part des réponses invalides (pas de liste lisible ou catégorie inventée) ;
        2. temps de génération par segment (secondes, GPU).
    Le few-shot allonge le prompt : plus lent, mais le format est souvent mieux respecté.
    """
    test = summary[summary["split"] == "test"].set_index("config").loc[
        [c for c in CONFIGS if c in set(summary[summary["split"] == "test"]["config"])]]
    labels = [CONFIG_NAMES[c] for c in test.index][::-1]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
    y = np.arange(len(test))
    ax1.barh(y, (test["invalid_rate"] * 100)[::-1], height=0.6, color=LLM_COLOR)
    ax2.barh(y, test["seconds_per_segment"][::-1], height=0.6, color="#898781")
    for yi, v in zip(y, (test["invalid_rate"] * 100)[::-1]):
        ax1.text(v + 0.3, yi, f"{v:.1f} %", va="center", fontsize=8.5, color=TEXT_SECONDARY)
    for yi, v in zip(y, test["seconds_per_segment"][::-1]):
        ax2.text(v * 1.01, yi, f"{v:.2f} s", va="center", fontsize=8.5, color=TEXT_SECONDARY)
    ax1.set_yticks(y, labels)
    ax1.set_xlabel("réponses invalides (% des segments du test)")
    ax2.set_xlabel("secondes par segment (génération, GPU)")
    ax1.set_xlim(0, max(5, test["invalid_rate"].max() * 100 * 1.25))
    ax2.set_xlim(0, test["seconds_per_segment"].max() * 1.25)
    for ax in (ax1, ax2):
        ax.grid(axis="x")
        ax.set_axisbelow(True)
    worst = test["invalid_rate"].idxmax()
    ratio = test["seconds_per_segment"].max() / max(test["seconds_per_segment"].min(), 1e-9)
    _header(fig, f"Au plus {test['invalid_rate'].max():.1%} de réponses invalides ({CONFIG_NAMES[worst]}) ; "
                 f"le prompt le plus long est {ratio:.0f}x plus lent",
            "Une réponse invalide compte comme « aucune catégorie », donc comme une erreur", top=0.86)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    _save(fig, "02_invalid_and_cost.png", show)


# -----------------------------------------------------------------------------
# Figure 03 — F1 par catégorie
# -----------------------------------------------------------------------------
def plot_f1_per_category(summary: pd.DataFrame, show=False) -> pd.DataFrame:
    """
    Barres groupées : F1 de test par catégorie pour la configuration LLM retenue,
    TF-IDF + LogReg (étape 1) et le meilleur transformer fine-tuné (étape 4) s'il existe.
    """
    scores = latest_scores("test")
    best = best_config(summary)
    series = {}
    llm = scores[(scores["step"] == STEP_NAME) & (scores["model"] == f"{MODEL_SHORT}_{best}")]
    tfidf = scores[(scores["step"] == "1_baseline") & (scores["model"] == "tfidf_logreg")]
    if not tfidf.empty:
        series["TF-IDF + LogReg"] = [tfidf.iloc[-1][f"f1_{c}"] for c in CATEGORIES]
    bt = best_transformer()
    if bt:
        part = scores[(scores["step"] == "4_transformers") & (scores["model"] == bt[0])]
        series[f"{'PrivBERT' if bt[0] == 'privbert' else 'BERT'} fine-tuné"] = \
            [part[f"f1_{c}"].mean() for c in CATEGORIES]
    series[f"LLM, {CONFIG_NAMES[best].lower()}"] = [llm.iloc[-1][f"f1_{c}"] for c in CATEGORIES]
    support = [int(llm.iloc[-1][f"support_{c}"]) for c in CATEGORIES]
    table = pd.DataFrame(series, index=CATEGORIES)
    table["support"] = support
    table.round(4).to_csv(OUTPUT_DIR / "f1_per_category.csv")
    table = table.sort_values("support")

    names = [c for c in table.columns if c != "support"]
    colors = [TFIDF_COLOR if n.startswith("TF-IDF") else (LLM_COLOR if n.startswith("LLM") else TRANSFORMER_COLOR)
              for n in names]
    y = np.arange(len(table))
    h = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(9, 7))
    for k, (name, color) in enumerate(zip(names, colors)):
        ax.barh(y + (len(names) / 2 - k - 0.5) * h, table[name], height=h * 0.9, color=color, label=name)
    ax.set_yticks(y, [f"{SHORT_NAMES[c]}  (n={int(n)})" for c, n in table["support"].items()])
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 sur le test")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=len(names), fontsize=8.5)

    llm_col = names[-1]
    if "TF-IDF + LogReg" in table:
        gap = (table[llm_col] - table["TF-IDF + LogReg"]).sort_values()
        title = (f"Sans entraînement, le LLM dépasse le TF-IDF sur {int((gap > 0).sum())} catégorie"
                 f"{'s' if (gap > 0).sum() > 1 else ''} sur 10")
        sub = (f"Meilleur écart : {SHORT_NAMES[gap.index[-1]]} ({gap.iloc[-1]:+.2f}) ; pire : "
               f"{SHORT_NAMES[gap.index[0]]} ({gap.iloc[0]:+.2f}). n = segments du test")
    else:
        title, sub = "F1 par catégorie du LLM", "n = segments du test"
    ax.set_title(title, pad=22)
    _subtitle(ax, sub)
    _save(fig, "03_f1_per_category.png", show)
    return table


# -----------------------------------------------------------------------------
# Figure 04 — Comparaison finale de tous les modèles du projet
# -----------------------------------------------------------------------------
def plot_final_comparison(summary: pd.DataFrame, show=False) -> pd.DataFrame:
    """
    Une ligne par approche, du Dummy (en haut) au LLM (en bas) : macro-F1 de test
    de chaque seed (points), moyenne (trait), étendue entre seeds.
    Pour le LLM : le meilleur zero-shot et le meilleur few-shot (choisis sur la validation).
    La ligne pointillée marque TF-IDF + LogReg, la référence de l'étape 1.

    Returns:
        pd.DataFrame: tableau final (final_comparison.csv).
    """
    scores = latest_scores("test")
    ladder = list(LADDER)
    zero_shot = best_config(summary, [c for c in CONFIGS if c.startswith("zs")])
    ladder.append((STEP_NAME, f"{MODEL_SHORT}_{zero_shot}", f"Qwen3-8B, {CONFIG_NAMES[zero_shot].lower()}",
                   "LLM sans entraînement"))
    few = [c for c in CONFIGS if c.startswith("fs") and c in set(summary["config"])]
    if few:
        few_shot = best_config(summary, few)
        ladder.append((STEP_NAME, f"{MODEL_SHORT}_{few_shot}", f"Qwen3-8B, {CONFIG_NAMES[few_shot].lower()}",
                       "LLM sans entraînement"))

    rows = []
    for step, model, label, family in ladder:
        part = scores[(scores["step"] == step) & (scores["model"] == model)]
        if not part.empty:
            rows.append({"step": step, "model": model, "label": label, "family": family,
                         "values": part["macro_f1"].to_list(), "mean": part["macro_f1"].mean(),
                         "std": part["macro_f1"].std() if len(part) > 1 else np.nan, "n_seeds": len(part)})
    table = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(9.5, 0.9 + 0.5 * len(table)))
    y = np.arange(len(table))[::-1]
    for yi, (_, r) in zip(y, table.iterrows()):
        color = FAMILY_COLORS[r["family"]]
        if r["n_seeds"] > 1:
            ax.plot([min(r["values"]), max(r["values"])], [yi, yi], color=color, linewidth=2, alpha=0.45)
        ax.scatter(r["values"], [yi] * len(r["values"]), s=30, color=color, zorder=3)
        ax.plot([r["mean"]] * 2, [yi - 0.25, yi + 0.25], color=color, linewidth=2.5)
        ax.text(0.99, yi, f"{r['mean']:.3f}" + (f" ± {r['std']:.3f}" if r["n_seeds"] > 1 else ""),
                va="center", ha="right", fontsize=8.5, color=TEXT_SECONDARY)
    if "tfidf_logreg" in set(table["model"]):
        ax.axvline(table.set_index("model").loc["tfidf_logreg", "mean"], color=TFIDF_COLOR,
                   linestyle=":", linewidth=1.2)
    ax.set_yticks(y, table["label"])
    ax.set_xlim(0, 1)
    ax.set_xlabel("macro-F1 sur le test (23 politiques, 898 segments, même split pour tous)")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, label=f)
               for f, c in FAMILY_COLORS.items() if f in set(table["family"])]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8)

    best = table.loc[table["mean"].idxmax()]
    trained = table[~table["family"].isin(["Baseline", "LLM sans entraînement"])]["mean"].max()
    llm_best = table[table["family"] == "LLM sans entraînement"]["mean"].max()
    ax.set_title(f"Meilleure approche sur le test : {best['label']} ({best['mean']:.3f})", pad=22)
    _subtitle(ax, f"Meilleur LLM sans entraînement : {llm_best:.3f} ; meilleur modèle entraîné : {trained:.3f}. "
                  "Points = seeds, trait = moyenne, pointillés = TF-IDF + LogReg")
    _save(fig, "04_final_comparison.png", show)

    out = table.drop(columns="values")
    out.round(4).to_csv(OUTPUT_DIR / "final_comparison.csv", index=False)
    return out


# -----------------------------------------------------------------------------
# Tableau — Exemples d'erreurs du LLM retenu
# -----------------------------------------------------------------------------
def error_examples(summary: pd.DataFrame, n_per_category: int = 3) -> pd.DataFrame:
    """
    Erreurs de la configuration retenue sur le test, avec le texte du segment et la réponse
    brute du LLM : pour chaque catégorie, quelques faux négatifs et faux positifs, puis
    des exemples de réponses invalides. Utile pour la discussion dans la présentation.
    """
    best = best_config(summary)
    path = OUTPUT_DIR / "responses" / f"{best}_test.jsonl"
    responses = {json.loads(line)["idx"]: json.loads(line)["response"]
                 for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}
    _, _, test = load_split()
    rows = []

    def labels_of(vector):
        return " | ".join(c for c, v in zip(CATEGORIES, vector) if v)

    parsed = {i: parse_response(responses[i]) for i in responses}
    truth = {i: [int(c in test.loc[i, "label_list"]) for c in CATEGORIES] for i in responses}
    for k, cat in enumerate(CATEGORIES):
        for kind, cond in (("faux négatif", lambda t, p: t[k] == 1 and p[k] == 0),
                           ("faux positif", lambda t, p: t[k] == 0 and p[k] == 1)):
            hits = [i for i in sorted(responses) if parsed[i]["valid"] and cond(truth[i], parsed[i]["vector"])]
            for i in hits[:n_per_category]:
                rows.append({"category": cat, "error_type": kind, "true_labels": labels_of(truth[i]),
                             "llm_response": responses[i], "policy": test.loc[i, "policy"],
                             "segment_id": int(test.loc[i, "segment_id"]), "text": test.loc[i, "text"]})
    for i in [i for i in sorted(responses) if not parsed[i]["valid"]][:20]:
        rows.append({"category": "", "error_type": "réponse invalide", "true_labels": labels_of(truth[i]),
                     "llm_response": responses[i], "policy": test.loc[i, "policy"],
                     "segment_id": int(test.loc[i, "segment_id"]), "text": test.loc[i, "text"]})
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT_DIR / "llm_errors_examples.csv", index=False)
    print(f"    -> llm_errors_examples.csv ({len(table)} exemples, configuration {best})")
    return table


# =============================================================================
# ÉTAPE 3 — Enchaînement
# =============================================================================
def main(show=False):
    """Génère les 4 figures et les tableaux de l'étape 5."""
    print(f"Figures dans {STEP_FIGURES_DIR}")
    summary = load_summary()
    plot_prompt_and_k(summary, show)
    plot_invalid_and_cost(summary, show)
    plot_f1_per_category(summary, show)
    plot_final_comparison(summary, show)
    error_examples(summary)
    if show:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Étape 5 : figures LLM et comparaison finale (Grp 9).")
    parser.add_argument("--show", action="store_true", help="Affiche les figures en plus de les sauvegarder.")
    args = parser.parse_args()
    main(args.show)
