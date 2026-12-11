"""
analysis_gdpr_score.py — Étape 6 : figures du score RGPD pour les diapos
========================================================================

Rôle
----
Transformer les CSV de run_gdpr_score.py en trois figures. Ce script ne calcule
aucun score : il relit results/6_gdpr_score/. Chaque figure répond à une question :

    01_gold_scores.png      Quelles notes les juristes donneraient-ils aux 23 politiques du test ?
                            Quelles mentions manquent le plus souvent ?
    02_model_ranking.png    Quel modèle note les politiques le plus fidèlement ?
    03_pred_vs_gold.png     Pour le modèle le plus fidèle : où se trompe-t-il, et dans quel sens ?

Déroulé
-------
    Étape 1 : chargement des résultats et noms affichés
    Étape 2 : une fonction par figure
    Étape 3 : enchaînement (main)

Prérequis : run_gdpr_score.py.

Utilisation
-----------
    python analysis_gdpr_score.py          # enregistre les figures
    python analysis_gdpr_score.py --show   # les affiche aussi

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""

# =============================================================================
# IMPORTS
# =============================================================================
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import gdpr_config  # noqa: F401  (doit être importé avant les modules de l'étape 0)
# Le style des figures est partagé avec l'étape 0 (importer dataset_analysis l'applique)
from dataset_analysis import BLUE, TEXT, TEXT_SECONDARY, _subtitle
from gdpr_config import MENTIONS, MIN_SEGMENTS, OUTPUT_DIR, STEP_FIGURES_DIR
from gdpr_score import MENTION_NAMES

FAMILY_COLORS = {"Classique (étape 1)": "#6250d6", "CNN (étape 3)": "#1baf7a",
                 "Transformer (étape 4)": "#eb6834", "LLM (étape 5)": "#e34948", "Référence": "#b5b3ac"}
MODEL_NAMES = {
    "tfidf_logreg": "TF-IDF + LogReg", "tfidf_linear_svc": "TF-IDF + LinearSVC",
    "tfidf_random_forest": "TF-IDF + Random Forest", "cnn_random": "CNN, embeddings aléatoires",
    "cnn_glove_finetune": "CNN, GloVe affiné", "cnn_glove_frozen": "CNN, GloVe gelé",
    "bert": "BERT base (fine-tuné)", "privbert": "PrivBERT (fine-tuné)",
    "llm_zs_names": "LLM zero-shot, noms seuls", "llm_zs_definitions": "LLM zero-shot, définitions",
    "llm_fs_k1": "LLM few-shot, 1 ex./catégorie", "llm_fs_k3": "LLM few-shot, 3 ex./catégorie",
    "llm_fs_k5": "LLM few-shot, 5 ex./catégorie", "score_constant": "Note constante (moyenne du train)",
}


def _save(fig, name: str, show: bool):
    """Enregistre une figure en PNG (200 dpi) dans figures/6_gdpr_score/."""
    STEP_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(STEP_FIGURES_DIR / name, dpi=200, bbox_inches="tight")
    print(f"    -> {name}")
    if not show:
        plt.close(fig)


def _site(policy: str) -> str:
    """Nom lisible d'une politique : "1106_allstate.com" -> "allstate.com"."""
    return policy.split("_", 1)[-1]


# =============================================================================
# ÉTAPE 2 — Figures
# =============================================================================

# -----------------------------------------------------------------------------
# Figure 01 — Les notes des juristes
# -----------------------------------------------------------------------------
def plot_gold_scores(show=False) -> pd.DataFrame:
    """
    Deux panneaux :
        1. score vrai de chaque politique du test, de la meilleure à la moins bonne ;
        2. nombre de politiques (sur 23) qui couvrent chaque mention, avec son poids.
    Le panneau 2 montre quelles mentions départagent les politiques : une mention
    couverte par les 23 ne fait varier aucune note.
    """
    gold = pd.read_csv(OUTPUT_DIR / "gold_scores.csv", index_col="policy").sort_values("score")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.5), gridspec_kw={"width_ratios": [1, 1.15]})

    # --- 1. Score de chaque politique ---------------------------------------------
    y = np.arange(len(gold))
    ax1.barh(y, gold["score"], height=0.7, color=BLUE)
    for yi, v in zip(y, gold["score"]):
        ax1.text(v + 1, yi, f"{v:.0f}", va="center", fontsize=8, color=TEXT_SECONDARY)
    ax1.set_yticks(y, [_site(p) for p in gold.index], fontsize=8.5)
    ax1.set_xlim(0, 110)
    ax1.set_xlabel("score vrai sur 100 (annotations des juristes)")
    ax1.set_title("Score de chaque politique du test", fontsize=10.5)
    ax1.grid(axis="x")
    ax1.set_axisbelow(True)

    # --- 2. Mentions couvertes ----------------------------------------------------
    counts = gold[MENTION_NAMES].sum().sort_values()
    weights = {name: w for name, _, w in MENTIONS}
    y2 = np.arange(len(counts))
    ax2.barh(y2, counts, height=0.7, color=BLUE)
    for yi, (name, n) in zip(y2, counts.items()):
        ax2.text(n + 0.3, yi, f"{n}/{len(gold)}", va="center", fontsize=8.5, color=TEXT_SECONDARY)
    ax2.set_yticks(y2, [f"{name}  (poids {weights[name]:g})" for name in counts.index], fontsize=8.5)
    ax2.set_xlim(0, len(gold) + 3)
    ax2.set_xlabel("politiques du test couvrant la mention")
    ax2.set_title("Mentions couvertes", fontsize=10.5)
    ax2.grid(axis="x")
    ax2.set_axisbelow(True)

    n_full = int((gold["score"] == 100).sum())
    rarest = counts.index[0]
    fig.suptitle(f"Les juristes donneraient de {gold['score'].min():.0f} à 100 ; {n_full} politiques sur "
                 f"{len(gold)} couvrent tout, « {rarest} » manque le plus souvent",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.01, 0.935, f"Mention couverte = au moins {MIN_SEGMENTS} segment annoté dans la catégorie "
             "OPP-115 correspondante. Politiques de 2015, avant le RGPD", fontsize=9.5, color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, "01_gold_scores.png", show)
    return gold


# -----------------------------------------------------------------------------
# Figure 02 — Classement des modèles par écart moyen
# -----------------------------------------------------------------------------
def plot_model_ranking(show=False) -> pd.DataFrame:
    """
    Une ligne par modèle, du plus fidèle (en haut) au moins fidèle : écart moyen entre score
    prédit et score vrai (points sur 100). Pour les modèles à 3 seeds : moyenne (point) et
    ± 1 écart-type (trait). La note constante (moyenne du train) sert de repère : un modèle
    utile doit faire nettement mieux. Le sens de l'écart (biais) est écrit à droite.
    """
    ranking = pd.read_csv(OUTPUT_DIR / "model_ranking.csv")
    fig, ax = plt.subplots(figsize=(9, 1.2 + 0.48 * len(ranking)))
    y = np.arange(len(ranking))[::-1]
    for yi, (_, r) in zip(y, ranking.iterrows()):
        color = FAMILY_COLORS.get(r["family"], TEXT_SECONDARY)
        if r["n_seeds"] > 1 and not np.isnan(r["mae_std"]):
            ax.plot([r["mae_mean"] - r["mae_std"], r["mae_mean"] + r["mae_std"]], [yi, yi],
                    color=color, linewidth=2.5, alpha=0.5)
        ax.scatter(r["mae_mean"], yi, s=55, color=color, zorder=3)
        std = "" if np.isnan(r["mae_std"]) else f" ± {r['mae_std']:.1f}"
        sens = "surnote" if r["bias_mean"] > 0.5 else ("sous-note" if r["bias_mean"] < -0.5 else "biais nul")
        ax.text(1.0, yi, f"{r['mae_mean']:.1f}{std}  ({sens} {r['bias_mean']:+.1f})", transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=8.5, color=TEXT_SECONDARY)
    ref = ranking[ranking["model"] == "score_constant"]
    if not ref.empty:
        ax.axvline(ref["mae_mean"].iloc[0], color=FAMILY_COLORS["Référence"], linestyle="--", linewidth=1.2)
    ax.set_yticks(y, [MODEL_NAMES.get(m, m) for m in ranking["model"]])
    ax.set_xlim(0, ranking["mae_mean"].max() * 1.55)
    ax.set_xlabel("écart moyen |score prédit - score vrai| sur les 23 politiques (points sur 100, plus petit = mieux)")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, label=f)
               for f, c in FAMILY_COLORS.items() if f in set(ranking["family"])]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=len(handles), fontsize=8)

    models = ranking[ranking["model"] != "score_constant"]
    best = models.iloc[0]
    text = f"{MODEL_NAMES.get(best['model'], best['model'])} note le plus fidèlement : {best['mae_mean']:.1f} points d'écart"
    if not ref.empty:
        text += f", contre {ref['mae_mean'].iloc[0]:.1f} pour une note constante"
    ax.set_title(text, pad=22, fontsize=11)
    _subtitle(ax, "Points = moyenne (sur les seeds pour CNN et transformers), trait = ± 1 écart-type ; "
                  "pointillés = note constante")
    _save(fig, "02_model_ranking.png", show)
    return ranking


# -----------------------------------------------------------------------------
# Figure 03 — Score prédit contre score vrai, modèle le plus fidèle
# -----------------------------------------------------------------------------
def plot_pred_vs_gold(show=False):
    """
    Un point par politique du test : score vrai (x) et score prédit (y) par le modèle à
    l'écart moyen le plus faible (moyenne des seeds s'il en a plusieurs). Sur la diagonale,
    la note est exacte ; au-dessus, le modèle surnote ; en dessous, il sous-note.
    Les scores ne prennent que quelques valeurs : les points superposés sont décalés légèrement.
    """
    ranking = pd.read_csv(OUTPUT_DIR / "model_ranking.csv")
    best = ranking[ranking["model"] != "score_constant"].iloc[0]["model"]
    scores = pd.read_csv(OUTPUT_DIR / "policy_scores.csv")
    part = scores[scores["model"] == best].groupby("policy")[["gold_score", "pred_score"]].mean()

    rng = np.random.default_rng(0)
    jitter = rng.uniform(-0.8, 0.8, size=(len(part), 2))         # décalage visuel seulement
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([30, 102], [30, 102], color=TEXT_SECONDARY, linestyle="--", linewidth=1)
    ax.scatter(part["gold_score"] + jitter[:, 0], part["pred_score"] + jitter[:, 1], s=45, color=BLUE,
               alpha=0.8, zorder=3)
    # Nom des politiques les plus mal notées
    errors = (part["pred_score"] - part["gold_score"]).abs().sort_values(ascending=False)
    for policy in errors.index[:3]:
        if errors[policy] >= 5:
            ax.annotate(_site(policy), (part.loc[policy, "gold_score"], part.loc[policy, "pred_score"]),
                        xytext=(6, -10), textcoords="offset points", fontsize=8, color=TEXT)
    ax.set_xlim(30, 103)
    ax.set_ylim(30, 103)
    ax.set_xlabel("score vrai (juristes)")
    ax.set_ylabel("score prédit (modèle)")
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.text(32, 98, "le modèle surnote", fontsize=8.5, color=TEXT_SECONDARY)
    ax.text(80, 33, "le modèle sous-note", fontsize=8.5, color=TEXT_SECONDARY)

    exact = int((part["pred_score"].round(6) == part["gold_score"].round(6)).sum())
    ax.set_title(f"{MODEL_NAMES.get(best, best)} : {exact} politiques sur {len(part)} notées exactement",
                 pad=22, fontsize=11)
    _subtitle(ax, "Un point par politique du test ; diagonale = note exacte")
    _save(fig, "03_pred_vs_gold.png", show)


# =============================================================================
# ÉTAPE 3 — Enchaînement
# =============================================================================
def main(show=False):
    """Génère les 3 figures de l'étape 6."""
    print(f"Figures dans {STEP_FIGURES_DIR}")
    plot_gold_scores(show)
    plot_model_ranking(show)
    plot_pred_vs_gold(show)
    if show:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Étape 6 : figures du score RGPD (Grp 9).")
    parser.add_argument("--show", action="store_true", help="Affiche les figures en plus de les sauvegarder.")
    args = parser.parse_args()
    main(args.show)
