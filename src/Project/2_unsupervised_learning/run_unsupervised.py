"""
run_unsupervised.py — Étape 2 : thèmes (NMF) et clusters (KMeans) sur OPP-115
==============================================================================

Question de l'étape
-------------------
Les catégories définies par les juristes se retrouvent-elles dans le texte
SANS aucune étiquette ? Autrement dit : si on laisse un algorithme regrouper
les segments uniquement d'après leurs mots, retrouve-t-il « Data Security »,
« Policy Change »... ? Et ces regroupements aident-ils un classifieur ?

Déroulé
-------
    Étape 1 : charger le split (les étiquettes ne servent qu'à l'évaluation)
    Étape 2 : TF-IDF « lisible » (sans mots outils), appris sur le train
    Étape 3 : balayage de k = 5..20 pour NMF et KMeans
              -> cohérence NPMI, silhouette, ARI / NMI (train et test)
    Étape 4 : analyse détaillée à k = 10 : mots-clés, lien avec les catégories
    Étape 5 : projection t-SNE des segments du train (pour les figures)
    Étape 6 : thèmes NMF comme features d'une LogReg (protocole commun :
              seuils réglés sur la validation, mesure sur le test)
    Étape 7 : résumé

Règles respectées
-----------------
    - NMF, SVD et KMeans sont appris sur le TRAIN uniquement, sans étiquettes.
      Le test est seulement transformé (nmf.transform, kmeans.predict).
    - Les catégories annotées ne servent qu'à MESURER l'accord, après coup.
    - L'expérience « features » suit exactement le protocole de l'étape 1.

Sorties (results/2_unsupervised/)
---------------------------------
    k_selection.csv          métriques pour chaque k et chaque méthode
    nmf_topics.csv           thèmes à k=10 : mots-clés, cohérence, catégorie la plus proche
    kmeans_clusters.csv      clusters à k=10 : mots-clés, taille, catégorie la plus proche
    agreement_k10.csv        ARI / NMI à k=10, train et test
    train_assignments.csv    thème / cluster de chaque segment du train + coordonnées t-SNE
    topic_features.csv       macro-F1 des LogReg avec thèmes comme features
    results/results.csv      lignes "2_topic_features" (val et test)

Utilisation
-----------
    python run_unsupervised.py                 # tout (≈ 1 à 2 min)
    python run_unsupervised.py --skip_tsne     # sans la projection t-SNE

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""

# =============================================================================
# IMPORTS
# =============================================================================
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import Normalizer

import unsupervised_config  # noqa: F401  (doit être importé avant les modules de l'étape 0)
from config import CATEGORIES
from evaluation import evaluate_with_validation, load_results
from train_test_policies_splitting import get_xy, load_split
from unsupervised_config import (FEATURE_K_VALUES, FEATURE_STEP_NAME, K_DETAIL, K_RANGE, OUTPUT_DIR,
                                 RANDOM_STATE, SUPERVISED_SUMMARY, TFIDF_PARAMS)
from unsupervised_models import (agreement_with_categories, dominant_topic, fit_kmeans, fit_lsa, fit_nmf,
                                 fit_tfidf, group_category_table, kmeans_term_weights, npmi_coherence,
                                 silhouette, top_words)


# =============================================================================
# ÉTAPES 1 et 2 — Données et représentation TF-IDF
# =============================================================================
def prepare(data_only=False) -> dict:
    """
    Charge le split et construit les représentations apprises sur le train.

    Returns:
        dict: DataFrames, textes, matrices multi-label, TF-IDF (train/val/test),
        matrice binaire du train (pour la cohérence NPMI), LSA (train/test).
    """
    train, val, test = load_split()
    d = {"train": train, "val": val, "test": test}
    for name, df in d.copy().items():
        d[f"X_{name}"], d[f"Y_{name}"] = get_xy(df)
    print(f"[1] Train {len(train)} segments | test {len(test)} "
          f"(étiquettes utilisées seulement pour évaluer)")
    if data_only:
        return d

    # TF-IDF appris sur le train, appliqué aux autres ensembles
    d["vectorizer"], d["T_train"] = fit_tfidf(d["X_train"])
    d["T_test"] = d["vectorizer"].transform(d["X_test"])
    d["B_train"] = (d["T_train"] > 0).astype(int)          # présence / absence des mots
    d["vocabulary"] = d["vectorizer"].get_feature_names_out()

    # LSA (SVD + normalisation) apprise sur le train, une seule fois pour tous les k
    d["lsa"], d["Z_train"] = fit_lsa(d["T_train"])
    d["Z_test"] = d["lsa"].transform(d["T_test"])
    print(f"[2] TF-IDF sans mots outils : {len(d['vocabulary'])} mots ; LSA : {d['Z_train'].shape[1]} dimensions")
    return d


# =============================================================================
# ÉTAPE 3 — Balayage du nombre de thèmes / clusters
# =============================================================================
def scan_k(d: dict) -> pd.DataFrame:
    """
    Pour chaque k, entraîne NMF et KMeans sur le train et calcule leurs mesures.

    Mesures :
        NMF    : cohérence NPMI moyenne des thèmes (qualité interne, sans étiquettes)
        KMeans : silhouette (qualité interne, sans étiquettes)
        les deux : ARI et NMI face aux catégories, sur le train et sur le test
                   (segments à une seule catégorie)
    Les mesures internes disent si les groupes sont « propres » ; ARI / NMI disent
    s'ils ressemblent aux catégories des juristes. Les deux ne vont pas forcément ensemble.

    Args:
        d: sortie de prepare().

    Returns:
        pd.DataFrame: une ligne par (méthode, k).
    """
    rows = []
    for k in K_RANGE:
        # --- NMF ---------------------------------------------------------------
        nmf = fit_nmf(d["T_train"], k)
        topics_train = dominant_topic(nmf.transform(d["T_train"]))
        topics_test = dominant_topic(nmf.transform(d["T_test"]))
        coherence = npmi_coherence(nmf.components_, d["B_train"])
        tr = agreement_with_categories(topics_train, d["Y_train"])
        te = agreement_with_categories(topics_test, d["Y_test"])
        rows.append({"method": "nmf", "k": k, "coherence_npmi": coherence.mean(),
                     "reconstruction_error": nmf.reconstruction_err_, "silhouette": np.nan,
                     "ari_train": tr["ari"], "nmi_train": tr["nmi"],
                     "ari_test": te["ari"], "nmi_test": te["nmi"]})

        # --- KMeans --------------------------------------------------------------
        km = fit_kmeans(d["Z_train"], k)
        clusters_test = km.predict(d["Z_test"])
        tr = agreement_with_categories(km.labels_, d["Y_train"])
        te = agreement_with_categories(clusters_test, d["Y_test"])
        rows.append({"method": "kmeans", "k": k, "coherence_npmi": np.nan, "inertia": km.inertia_,
                     "silhouette": silhouette(d["Z_train"], km.labels_),
                     "ari_train": tr["ari"], "nmi_train": tr["nmi"],
                     "ari_test": te["ari"], "nmi_test": te["nmi"]})
        print(f"    k={k:>2} | NMF NPMI {coherence.mean():.3f} ARI test {rows[-2]['ari_test']:.3f} "
              f"| KMeans silhouette {rows[-1]['silhouette']:.3f} ARI test {rows[-1]['ari_test']:.3f}")

    scan = pd.DataFrame(rows)
    scan.to_csv(OUTPUT_DIR / "k_selection.csv", index=False)
    return scan


# =============================================================================
# ÉTAPE 4 — Analyse détaillée à k = K_DETAIL
# =============================================================================
def detail(d: dict, k: int = K_DETAIL) -> dict:
    """
    Décrit chaque thème NMF et chaque cluster KMeans à k fixé.

    Pour chaque groupe : ses mots-clés, sa taille, la part de ses segments dans
    chaque catégorie, et la catégorie la plus proche (pour le nommer).
    Calcule aussi ARI / NMI à ce k sur le train et le test.

    Args:
        d: sortie de prepare().
        k: nombre de thèmes / clusters.

    Returns:
        dict: thème et cluster de chaque segment du train (utilisés par le t-SNE).
    """
    # --- 4.1 NMF -----------------------------------------------------------------
    nmf = fit_nmf(d["T_train"], k)
    topics_train = dominant_topic(nmf.transform(d["T_train"]))
    topics_test = dominant_topic(nmf.transform(d["T_test"]))
    nmf_table = group_category_table(topics_train, d["Y_train"], k)
    nmf_table.insert(0, "group", range(k))
    nmf_table.insert(1, "top_words", [", ".join(w) for w in top_words(nmf.components_, d["vocabulary"])])
    # Poids des mêmes mots dans le thème (ligne de H), pour les barres de la figure 02
    nmf_table.insert(2, "top_weights", [", ".join(f"{v:.4f}" for v in np.sort(row)[::-1][:len(w)])
                                        for row, w in zip(nmf.components_,
                                                          top_words(nmf.components_, d["vocabulary"]))])
    nmf_table.insert(3, "coherence_npmi", npmi_coherence(nmf.components_, d["B_train"]))
    nmf_table.to_csv(OUTPUT_DIR / "nmf_topics.csv", index=False)

    # --- 4.2 KMeans ----------------------------------------------------------------
    km = fit_kmeans(d["Z_train"], k)
    clusters_test = km.predict(d["Z_test"])
    km_table = group_category_table(km.labels_, d["Y_train"], k)
    km_table.insert(0, "group", range(k))
    km_table.insert(1, "top_words", [", ".join(w) for w in
                                     top_words(kmeans_term_weights(km, d["lsa"]), d["vocabulary"])])
    km_table.to_csv(OUTPUT_DIR / "kmeans_clusters.csv", index=False)

    # --- 4.3 Accord avec les catégories, train et test ---------------------------------
    rows = []
    for method, a_train, a_test in (("nmf", topics_train, topics_test),
                                    ("kmeans", km.labels_, clusters_test)):
        for split, a, Y in (("train", a_train, d["Y_train"]), ("test", a_test, d["Y_test"])):
            rows.append({"method": method, "k": k, "split": split, **agreement_with_categories(a, Y)})
    agreement = pd.DataFrame(rows)
    agreement.to_csv(OUTPUT_DIR / "agreement_k10.csv", index=False)

    print(f"\n[4] k={k} : thèmes NMF")
    for _, r in nmf_table.iterrows():
        print(f"    thème {r['group']} ({r['size']:>3} seg., NPMI {r['coherence_npmi']:.2f}) "
              f"-> {r['closest_category'][:30]:<30} | {r['top_words']}")
    print(agreement.round(3).to_string(index=False))
    return {"nmf_topic": topics_train, "kmeans_cluster": km.labels_}


# =============================================================================
# ÉTAPE 5 — Projection t-SNE (pour les figures)
# =============================================================================
def tsne_projection(d: dict, assignments: dict, skip: bool) -> pd.DataFrame:
    """
    Projette les segments du train en 2 dimensions avec t-SNE, depuis l'espace LSA.

    t-SNE place proches les segments qui sont proches dans l'espace d'origine.
    À lire avec prudence : les distances entre groupes éloignés et la taille
    des groupes sur la figure n'ont pas de sens précis ; seuls les voisinages en ont.
    perplexity=30 : chaque point est placé d'après ~30 voisins (valeur standard).

    Args:
        d: sortie de prepare().
        assignments: thème et cluster de chaque segment du train (étape 4).
        skip: ne pas calculer le t-SNE (coordonnées absentes du CSV).

    Returns:
        pd.DataFrame: un segment du train par ligne, avec ses catégories, son thème,
        son cluster et ses coordonnées t-SNE.
    """
    out = d["train"][["policy", "segment_id", "labels"]].copy()
    out["nmf_topic"] = assignments["nmf_topic"]
    out["kmeans_cluster"] = assignments["kmeans_cluster"]
    if not skip:
        print("\n[5] t-SNE sur les vecteurs LSA du train...")
        coords = TSNE(n_components=2, perplexity=30, init="pca", metric="cosine",
                      random_state=RANDOM_STATE).fit_transform(d["Z_train"])
        out["tsne_x"], out["tsne_y"] = coords[:, 0], coords[:, 1]
    out.to_csv(OUTPUT_DIR / "train_assignments.csv", index=False)
    return out


# =============================================================================
# ÉTAPE 6 — Les thèmes comme features d'un classifieur (protocole commun)
# =============================================================================
def topic_pipeline(k: int) -> Pipeline:
    """
    Transforme un texte en proportions de k thèmes NMF.

    TF-IDF lisible -> NMF (poids des k thèmes) -> normalisation L1
    (les poids d'un segment somment à 1 : ce sont des proportions de thèmes).
    """
    return Pipeline([("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
                     ("nmf", NMF(n_components=k, init="nndsvda", max_iter=500, random_state=RANDOM_STATE)),
                     ("proportions", Normalizer(norm="l1"))])


def topic_features(d: dict) -> pd.DataFrame:
    """
    Mesure si les thèmes NMF aident à classer les segments.

    Pour chaque k de FEATURE_K_VALUES, deux modèles :
        nmf<k>_logreg        : LogReg sur les seules proportions de thèmes
                               -> combien d'information sur les catégories tiennent
                                  dans k nombres trouvés sans étiquettes ?
        tfidf+nmf<k>_logreg  : TF-IDF de l'étape 1 + proportions de thèmes
                               -> les thèmes apportent-ils quelque chose de plus ?
    La LogReg reprend les meilleurs hyperparamètres de l'étape 1 (C, class_weight,
    n-grammes, min_df), sans nouvelle recherche : seule la représentation change.
    Évaluation : seuils réglés sur la validation, mesure sur le test (evaluation.py).

    Args:
        d: sortie de prepare(data_only=True) ou prepare().

    Returns:
        pd.DataFrame: macro/micro-F1 val et test de chaque modèle, plus la
        référence TF-IDF + LogReg de l'étape 1.
    """
    best = json.loads(SUPERVISED_SUMMARY.read_text(encoding="utf-8"))["logreg"]["best_params"]
    C = float(best["clf__estimator__C"])
    class_weight = None if best["clf__estimator__class_weight"] == "None" else best["clf__estimator__class_weight"]
    ngram = tuple(int(x) for x in best["tfidf__ngram_range"].strip("()").split(","))
    min_df = int(best["tfidf__min_df"])

    def logreg():
        return OneVsRestClassifier(LogisticRegression(C=C, class_weight=class_weight, solver="liblinear",
                                                      max_iter=2000, random_state=RANDOM_STATE))

    print(f"\n[6] Thèmes comme features (LogReg C={C}, class_weight={class_weight}, "
          f"TF-IDF {ngram}, min_df={min_df})")
    rows = []
    for k in FEATURE_K_VALUES:
        models = {
            f"nmf{k}_logreg": Pipeline([("topics", topic_pipeline(k)), ("clf", logreg())]),
            f"tfidf+nmf{k}_logreg": Pipeline([
                ("features", FeatureUnion([
                    ("words", TfidfVectorizer(lowercase=True, sublinear_tf=True, ngram_range=ngram, min_df=min_df)),
                    ("topics", topic_pipeline(k)),
                ])),
                ("clf", logreg()),
            ]),
        }
        for name, model in models.items():
            model.fit(d["X_train"], d["Y_train"])                       # train uniquement
            result = evaluate_with_validation(
                d["Y_val"], model.predict_proba(d["X_val"]), d["Y_test"], model.predict_proba(d["X_test"]),
                model_name=name, step=FEATURE_STEP_NAME, seed=RANDOM_STATE, verbose=False,
                params={"k": k, "C": C, "class_weight": class_weight, "ngram_range": ngram, "min_df": min_df})
            rows.append({"model": name, "k": k, "features": "thèmes seuls" if name.startswith("nmf")
                         else "TF-IDF + thèmes",
                         "val_macro_f1": result["val"]["macro_f1"], "test_macro_f1": result["test"]["macro_f1"],
                         "test_micro_f1": result["test"]["micro_f1"]})
            print(f"    {name:<22} val macro-F1 {rows[-1]['val_macro_f1']:.3f} | "
                  f"test macro-F1 {rows[-1]['test_macro_f1']:.3f}")

    # Référence : TF-IDF + LogReg de l'étape 1 (dernière évaluation enregistrée)
    ref = load_results(step="1_baseline")
    ref = ref[ref["model"] == "tfidf_logreg"].sort_values("timestamp").drop_duplicates("split", keep="last")
    ref = ref.set_index("split")
    rows.append({"model": "tfidf_logreg", "k": 0, "features": "TF-IDF seul (étape 1)",
                 "val_macro_f1": ref.loc["val", "macro_f1"], "test_macro_f1": ref.loc["test", "macro_f1"],
                 "test_micro_f1": ref.loc["test", "micro_f1"]})
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT_DIR / "topic_features.csv", index=False)
    return table


# =============================================================================
# ÉTAPE 7 — Enchaînement
# =============================================================================
def main(skip_tsne=False, skip_features=False):
    """
    Enchaîne les étapes 1 à 6.

    Args:
        skip_tsne: ne pas calculer la projection t-SNE.
        skip_features: ne pas faire l'expérience « thèmes comme features ».
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    d = prepare()                                        # Étapes 1 et 2
    print(f"\n[3] Balayage de k = {K_RANGE[0]}..{K_RANGE[-1]}")
    scan = scan_k(d)                                     # Étape 3
    assignments = detail(d)                              # Étape 4
    tsne_projection(d, assignments, skip_tsne)           # Étape 5
    if not skip_features:
        topic_features(d)                                # Étape 6

    # Résumé : k préféré par chaque critère
    print("\n[7] k préféré par critère")
    nmf, km = scan[scan["method"] == "nmf"], scan[scan["method"] == "kmeans"]
    for label, part, col in (("NMF, cohérence NPMI", nmf, "coherence_npmi"),
                             ("NMF, ARI (train)", nmf, "ari_train"),
                             ("KMeans, silhouette", km, "silhouette"),
                             ("KMeans, ARI (train)", km, "ari_train")):
        best = part.loc[part[col].idxmax()]
        print(f"    {label:<22} k = {int(best['k']):>2} ({best[col]:.3f})")
    print(f"Catégories annotées : {len(CATEGORIES)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Étape 2 : thèmes NMF et clusters KMeans (Grp 9).")
    parser.add_argument("--skip_tsne", action="store_true", help="Ne pas calculer la projection t-SNE.")
    parser.add_argument("--skip_features", action="store_true",
                        help="Ne pas faire l'expérience « thèmes comme features ».")
    args = parser.parse_args()
    main(args.skip_tsne, args.skip_features)
