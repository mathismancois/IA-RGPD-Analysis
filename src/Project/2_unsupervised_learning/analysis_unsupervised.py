"""
analysis_unsupervised.py — Étape 2 : figures de l'analyse non supervisée
========================================================================

Rôle
----
Transformer les sorties de run_unsupervised.py en figures pour la présentation.
Ce script n'entraîne rien : il relit les fichiers de results/2_unsupervised/.
Chaque figure répond à une question :

    01_k_selection.png            Combien de thèmes / clusters ? Les critères internes
                                  et l'accord avec les juristes disent-ils la même chose ?
    02_nmf_topics.png             Que racontent les 10 thèmes NMF ? À quelle catégorie
                                  chacun ressemble-t-il ?
    03_group_category_matrix.png  Quelles catégories se retrouvent dans chaque thème /
                                  cluster, et lesquelles n'émergent jamais seules ?
    04_tsne_categories.png        Les catégories forment-elles des zones distinctes
                                  quand on place les segments selon leurs mots ?
    05_tsne_clusters.png          Où se trouvent les clusters KMeans sur la même carte ?
    06_topic_features.png         Les thèmes aident-ils un classifieur ?

Déroulé
-------
    Étape 1 : chargement des résultats
    Étape 2 : une fonction par figure (01 à 06)
    Étape 3 : enchaînement (main)

Prérequis : run_unsupervised.py (et l'étape 1 pour la figure 06).

Utilisation
-----------
    python analysis_unsupervised.py          # enregistre les figures
    python analysis_unsupervised.py --show   # les affiche aussi

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""

# =============================================================================
# IMPORTS
# =============================================================================
import argparse

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import unsupervised_config  # noqa: F401  (doit être importé avant les modules de l'étape 0)
from config import CATEGORIES, LABEL_SEP
# Le style des figures est partagé avec l'étape 0 (importer dataset_analysis l'applique)
from dataset_analysis import BLUE, SEQUENTIAL, SHORT_NAMES, SURFACE, TEXT, TEXT_SECONDARY, _subtitle
from evaluation import load_results
from unsupervised_config import K_DETAIL, OUTPUT_DIR, STEP_FIGURES_DIR

METHOD_COLORS = {"nmf": "#2a78d6", "kmeans": "#eb6834"}
METHOD_NAMES = {"nmf": "NMF (thèmes)", "kmeans": "KMeans (clusters)"}
BACKGROUND_POINT = "#d9d8d2"     # points non mis en valeur sur les t-SNE
DUMMY_COLOR = "#b5b3ac"


def _save(fig, name: str, show: bool):
    """Enregistre une figure en PNG (200 dpi) dans figures/2_unsupervised/."""
    STEP_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(STEP_FIGURES_DIR / name, dpi=200, bbox_inches="tight")
    print(f"    -> {name}")
    if not show:
        plt.close(fig)


def _header(fig, title: str, subtitle: str, top: float = 0.9):
    """Titre (la conclusion) et sous-titre (comment lire) d'une figure à plusieurs panneaux."""
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.01, top + 0.005, subtitle, fontsize=9.5, color=TEXT_SECONDARY)


def _group_label(row, n_words=3) -> str:
    """Étiquette courte d'un groupe : numéro + ses premiers mots-clés."""
    words = row["top_words"].split(", ")[:n_words]
    return f"{row['group']} : {', '.join(words)}"


# =============================================================================
# ÉTAPE 2 — Figures
# =============================================================================

# -----------------------------------------------------------------------------
# Figure 01 — Choix du nombre de thèmes / clusters
# -----------------------------------------------------------------------------
def plot_k_selection(show=False) -> pd.DataFrame:
    """
    Trois panneaux en fonction de k :
        1. cohérence NPMI des thèmes NMF (qualité interne, sans étiquettes) ;
        2. silhouette des clusters KMeans (qualité interne, sans étiquettes) ;
        3. ARI face aux catégories, pour les deux méthodes, train (pointillés) et test.
    Chaque mesure a sa propre échelle : un panneau par mesure, jamais deux axes.
    La ligne verticale marque k = 10, le nombre de catégories annotées.

    Returns:
        pd.DataFrame: k_selection.csv.
    """
    scan = pd.read_csv(OUTPUT_DIR / "k_selection.csv")
    nmf, km = scan[scan["method"] == "nmf"], scan[scan["method"] == "kmeans"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    panels = (
        (axes[0], [(nmf, "coherence_npmi", "nmf", "-")], "Cohérence NPMI (NMF)"),
        (axes[1], [(km, "silhouette", "kmeans", "-")], "Silhouette (KMeans)"),
        (axes[2], [(nmf, "ari_test", "nmf", "-"), (nmf, "ari_train", "nmf", "--"),
                   (km, "ari_test", "kmeans", "-"), (km, "ari_train", "kmeans", "--")],
         "ARI face aux catégories"),
    )
    for ax, series, ylabel in panels:
        for part, col, method, style in series:
            split = "train" if col.endswith("train") else ("test" if col.endswith("test") else "")
            label = f"{METHOD_NAMES[method]}{', ' + split if split else ''}"
            ax.plot(part["k"], part[col], color=METHOD_COLORS[method], linestyle=style, linewidth=2,
                    marker="o" if style == "-" else None, markersize=4, label=label)
        ax.axvline(K_DETAIL, color=TEXT_SECONDARY, linestyle=":", linewidth=1)
        ax.set_xlabel("k (nombre de thèmes / clusters)")
        ax.set_title(ylabel, fontsize=10.5)
        ax.grid(True)
        ax.set_axisbelow(True)
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    axes[0].text(K_DETAIL + 0.2, axes[0].get_ylim()[0], " k = 10", fontsize=8, color=TEXT_SECONDARY,
                 va="bottom")

    best_ari = scan.loc[scan["ari_train"].idxmax()]
    _header(fig, "Les critères internes montent avec k, mais l'accord avec les juristes culmine "
                 f"vers k = {int(best_ari['k'])}",
            "Plus de groupes = groupes plus propres, pas forcément plus proches des catégories. "
            "Modèles appris sur le train ; ARI sur les segments à une seule catégorie")
    fig.tight_layout(rect=(0, 0.06, 1, 0.9))
    _save(fig, "01_k_selection.png", show)
    return scan


# -----------------------------------------------------------------------------
# Figure 02 — Les thèmes NMF à k = 10
# -----------------------------------------------------------------------------
def plot_nmf_topics(n_words=8, show=False) -> pd.DataFrame:
    """
    Un panneau par thème : ses mots les plus lourds (ligne de H) et, en titre,
    la catégorie la plus sur-représentée parmi ses segments.

    Returns:
        pd.DataFrame: nmf_topics.csv.
    """
    topics = pd.read_csv(OUTPUT_DIR / "nmf_topics.csv")
    n_cols = 5
    n_rows = int(np.ceil(len(topics) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 3.2 * n_rows))
    for ax, (_, t) in zip(axes.flat, topics.iterrows()):
        words = t["top_words"].split(", ")[:n_words][::-1]
        weights = [float(w) for w in t["top_weights"].split(", ")[:n_words]][::-1]
        ax.barh(range(len(words)), weights, height=0.7, color=BLUE)
        ax.set_yticks(range(len(words)), words, fontsize=8.5)
        ax.tick_params(axis="x", labelsize=7.5)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.set_title(f"Thème {t['group']} → {SHORT_NAMES[t['closest_category']]}", fontsize=9.5)
        # Taille et cohérence du thème, sous l'axe (pour ne pas recouvrir les barres)
        ax.set_xlabel(f"{t['size']} segments | cohérence NPMI {t['coherence_npmi']:.2f}", fontsize=8,
                      color=TEXT_SECONDARY)
    for ax in list(axes.flat)[len(topics):]:
        ax.axis("off")

    found = sorted(set(topics["closest_category"]))
    missing = [SHORT_NAMES[c] for c in CATEGORIES if c not in found]
    _header(fig, f"{len(found)} catégories sur 10 ressortent comme thème ; "
                 f"{', '.join(missing)} n'émergent pas seules",
            "Mots les plus lourds de chaque thème NMF (k = 10, train) ; → catégorie la plus "
            "sur-représentée parmi les segments du thème", top=0.925)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    _save(fig, "02_nmf_topics.png", show)
    return topics


# -----------------------------------------------------------------------------
# Figure 03 — Matrice groupe x catégorie
# -----------------------------------------------------------------------------
def plot_group_category_matrix(show=False):
    """
    Deux heatmaps (NMF, KMeans) : pour chaque groupe (ligne), part de ses segments
    qui contiennent chaque catégorie (colonne). Calculée sur tous les segments du
    train, multi-label compris : une ligne peut dépasser 100 % au total.
    """
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue_seq", SEQUENTIAL)
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.8))
    for ax, method, file in ((axes[0], "nmf", "nmf_topics.csv"), (axes[1], "kmeans", "kmeans_clusters.csv")):
        table = pd.read_csv(OUTPUT_DIR / file)
        values = table[CATEGORIES].to_numpy() * 100
        im = ax.imshow(values, cmap=cmap, vmin=0, vmax=100, aspect="auto")
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                if values[i, j] >= 5:
                    ax.text(j, i, f"{values[i, j]:.0f}", ha="center", va="center", fontsize=7.5,
                            color=SURFACE if values[i, j] > 55 else TEXT)
        ax.set_xticks(range(len(CATEGORIES)), [SHORT_NAMES[c] for c in CATEGORIES], rotation=40,
                      ha="right", fontsize=8.5)
        ax.set_yticks(range(len(table)), [_group_label(r) for _, r in table.iterrows()], fontsize=8.5)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(METHOD_NAMES[method], fontsize=10.5)
    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cbar.set_label("% des segments du groupe contenant la catégorie", color=TEXT_SECONDARY)
    cbar.outline.set_visible(False)
    _header(fig, "Sécurité et enfants ressortent nettement dans les deux méthodes ; "
                 "« Other » et First Party se diluent dans presque tous les groupes",
            "Lecture : une case foncée = la plupart des segments du groupe ont cette catégorie. "
            "k = 10, segments du train", top=0.925)
    fig.subplots_adjust(top=0.88, bottom=0.2, left=0.13, right=0.88, wspace=0.55)
    _save(fig, "03_group_category_matrix.png", show)


# -----------------------------------------------------------------------------
# Figures 04 et 05 — Projection t-SNE en petits multiples
# -----------------------------------------------------------------------------
def _tsne_small_multiples(points: pd.DataFrame, masks: list, titles: list, color: str):
    """
    Grille 2 x 5 : sur chaque panneau, tous les segments en gris clair et le
    sous-ensemble du panneau en couleur, au même endroit d'un panneau à l'autre.
    (10 groupes ne se distinguent pas avec 10 couleurs sur un seul nuage.)
    """
    fig, axes = plt.subplots(2, 5, figsize=(16, 7), sharex=True, sharey=True)
    for ax, mask, title in zip(axes.flat, masks, titles):
        ax.scatter(points["tsne_x"], points["tsne_y"], s=3, color=BACKGROUND_POINT, linewidths=0)
        ax.scatter(points.loc[mask, "tsne_x"], points.loc[mask, "tsne_y"], s=5, color=color, linewidths=0)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    return fig


def plot_tsne_categories(show=False):
    """
    Un panneau par catégorie : segments du train qui la contiennent, en couleur,
    sur la carte t-SNE. Une catégorie en paquet compact = facile à repérer par les
    mots ; une catégorie éparpillée = elle se confond avec les autres.
    """
    points = pd.read_csv(OUTPUT_DIR / "train_assignments.csv", keep_default_na=False)
    if "tsne_x" not in points:
        print("[!] coordonnées t-SNE absentes (run_unsupervised.py --skip_tsne) : figures 04 et 05 ignorées")
        return None
    labels = points["labels"].apply(lambda s: set(s.split(LABEL_SEP)) if s else set())
    masks = [labels.apply(lambda s, c=c: c in s) for c in CATEGORIES]
    titles = [f"{SHORT_NAMES[c]} (n={m.sum()})" for c, m in zip(CATEGORIES, masks)]
    fig = _tsne_small_multiples(points, masks, titles, BLUE)
    _header(fig, "Les catégories au vocabulaire propre forment des zones nettes ; les autres "
                 "s'étalent sur toute la carte",
            "t-SNE des vecteurs LSA (TF-IDF sans mots outils) des segments du train ; seuls les "
            "voisinages ont un sens, pas les distances entre zones", top=0.925)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    _save(fig, "04_tsne_categories.png", show)
    return points


def plot_tsne_clusters(show=False):
    """Un panneau par cluster KMeans (k = 10), sur la même carte t-SNE que la figure 04."""
    points = pd.read_csv(OUTPUT_DIR / "train_assignments.csv", keep_default_na=False)
    if "tsne_x" not in points:
        return None
    clusters = pd.read_csv(OUTPUT_DIR / "kmeans_clusters.csv")
    masks = [points["kmeans_cluster"] == g for g in clusters["group"]]
    titles = [f"Cluster {_group_label(r)}" for _, r in clusters.iterrows()]
    fig = _tsne_small_multiples(points, masks, titles, "#eb6834")
    _header(fig, "Certains clusters occupent une zone précise (sécurité, enfants, cookies), "
                 "les plus généraux s'étalent sur toute la carte",
            "Même carte t-SNE que la figure 04 ; titre = 3 mots-clés du cluster (centre ramené "
            "dans l'espace des mots)", top=0.925)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    _save(fig, "05_tsne_clusters.png", show)
    return points


# -----------------------------------------------------------------------------
# Figure 06 — Les thèmes comme features
# -----------------------------------------------------------------------------
def plot_topic_features(show=False) -> pd.DataFrame:
    """
    Barres : macro-F1 sur le test des LogReg avec thèmes seuls, TF-IDF seul
    (étape 1) et TF-IDF + thèmes, avec la baseline aléatoire stratifiée en gris.

    Returns:
        pd.DataFrame: topic_features.csv complété de la baseline Dummy.
    """
    table = pd.read_csv(OUTPUT_DIR / "topic_features.csv")
    dummy = load_results(step="1_baseline", split="test")
    dummy = dummy[dummy["model"] == "dummy_stratified"].sort_values("timestamp").iloc[-1]
    table = pd.concat([pd.DataFrame([{"model": "dummy_stratified", "k": 0, "features": "Dummy (aléatoire stratifié)",
                                      "test_macro_f1": dummy["macro_f1"], "test_micro_f1": dummy["micro_f1"]}]),
                       table], ignore_index=True)

    names = {"dummy_stratified": "Dummy (aléatoire stratifié)", "tfidf_logreg": "TF-IDF seul (étape 1)"}
    for k in table["k"].unique():
        if k:
            names[f"nmf{k}_logreg"] = f"{k} thèmes seuls"
            names[f"tfidf+nmf{k}_logreg"] = f"TF-IDF + {k} thèmes"
    order = ["dummy_stratified"] + [m for m in table["model"] if m.startswith("nmf")] + ["tfidf_logreg"] + \
            [m for m in table["model"] if m.startswith("tfidf+")]
    table = table.set_index("model").loc[order].reset_index()
    colors = [DUMMY_COLOR if m.startswith("dummy") else ("#eb6834" if m.startswith("nmf") else BLUE)
              for m in table["model"]]

    fig, ax = plt.subplots(figsize=(8.5, 4))
    y = np.arange(len(table))[::-1]
    ax.barh(y, table["test_macro_f1"], height=0.65, color=colors)
    for yi, v in zip(y, table["test_macro_f1"]):
        ax.text(v + 0.01, yi, f"{v:.3f}", va="center", fontsize=8.5, color=TEXT_SECONDARY)
    ax.set_yticks(y, [names[m] for m in table["model"]])
    ax.set_xlim(0, 1)
    ax.set_xlabel("macro-F1 sur le test (LogReg, seuils réglés sur la validation)")
    ax.grid(axis="x")
    ax.set_axisbelow(True)

    ref = table.set_index("model").loc["tfidf_logreg", "test_macro_f1"]
    best_topics = table[table["model"].str.startswith("nmf")]["test_macro_f1"].max()
    best_combo = table[table["model"].str.startswith("tfidf+")]["test_macro_f1"].max()
    ax.set_title(f"Quelques thèmes trouvés sans étiquettes suffisent pour {best_topics:.2f} de macro-F1, "
                 "mais n'ajoutent rien au TF-IDF", pad=22, fontsize=11)
    _subtitle(ax, f"Meilleur TF-IDF + thèmes : {best_combo:.3f} contre {ref:.3f} pour TF-IDF seul. "
                  "Mêmes hyperparamètres LogReg qu'à l'étape 1")
    _save(fig, "06_topic_features.png", show)
    return table


# =============================================================================
# ÉTAPE 3 — Enchaînement
# =============================================================================
def main(show=False):
    """Génère les 6 figures de l'étape 2."""
    print(f"Figures dans {STEP_FIGURES_DIR}")
    plot_k_selection(show)
    plot_nmf_topics(show=show)
    plot_group_category_matrix(show)
    plot_tsne_categories(show)
    plot_tsne_clusters(show)
    if (OUTPUT_DIR / "topic_features.csv").exists():
        plot_topic_features(show)
    else:
        print("[!] topic_features.csv absent (run_unsupervised.py --skip_features) : figure 06 ignorée")
    if show:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Étape 2 : figures non supervisées (Grp 9).")
    parser.add_argument("--show", action="store_true", help="Affiche les figures en plus de les sauvegarder.")
    args = parser.parse_args()
    main(args.show)
