"""
unsupervised_models.py — Méthodes et mesures de l'étape 2 (non supervisé)
=========================================================================

Rôle
----
Rassembler les briques réutilisées par run_unsupervised.py :
    - la représentation TF-IDF « lisible » (sans mots outils) ;
    - NMF : extraction de thèmes ;
    - LSA + KMeans : regroupement des segments en clusters ;
    - les mesures de qualité : cohérence NPMI, silhouette, ARI, NMI ;
    - les mots-clés de chaque thème ou cluster.

Aucune de ces méthodes n'utilise les catégories annotées pour apprendre.
Les catégories ne servent qu'APRÈS, pour mesurer si les groupes trouvés
ressemblent à ceux des juristes.

Thèmes (NMF) ou clusters (KMeans) ?
    - NMF décompose chaque segment en MÉLANGE de thèmes :
          segment ≈ 0.7 × thème « cookies » + 0.3 × thème « partenaires »
      Chaque thème est une liste de mots pondérés, donc facile à nommer.
      C'est cohérent avec le multi-label : un segment peut parler de plusieurs choses.
    - KMeans range chaque segment dans UN SEUL cluster (partition), le plus proche
      de son centre. Plus simple, mais ne peut pas représenter un segment mixte.
    Pour comparer aux catégories, on attribue à chaque segment son thème dominant
    (le plus grand poids NMF) ou son cluster.

Déroulé
-------
    Étape 1 : représentation TF-IDF
    Étape 2 : NMF (thèmes)
    Étape 3 : LSA + KMeans (clusters)
    Étape 4 : mesures de qualité
    Étape 5 : mots-clés et lien thème / catégorie

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

import unsupervised_config  # noqa: F401  (donne accès à 0_data_preparation)
from config import CATEGORIES
from unsupervised_config import N_SVD_COMPONENTS, N_TOP_WORDS, RANDOM_STATE, TFIDF_PARAMS


# =============================================================================
# ÉTAPE 1 — Représentation TF-IDF
# =============================================================================
def fit_tfidf(texts):
    """
    Apprend le vocabulaire TF-IDF sur les textes du train et les vectorise.

    Paramètres dans unsupervised_config.TFIDF_PARAMS : mots outils anglais retirés,
    mots trop rares (min_df) ou trop fréquents (max_df) retirés. Sans ce filtrage,
    les thèmes seraient dominés par "the", "we", "information".

    Args:
        texts: textes des segments du train.

    Returns:
        tuple: (vectoriseur entraîné, matrice TF-IDF creuse (n_segments, n_mots)).
    """
    vectorizer = TfidfVectorizer(**TFIDF_PARAMS)
    X = vectorizer.fit_transform(texts)
    return vectorizer, X


# =============================================================================
# ÉTAPE 2 — NMF : extraction de thèmes
# =============================================================================
def fit_nmf(X, k: int) -> NMF:
    """
    Factorise la matrice TF-IDF en k thèmes : X ≈ W × H.

        W (n_segments, k) : poids de chaque thème dans chaque segment
        H (k, n_mots)     : poids de chaque mot dans chaque thème
    Toutes les valeurs sont positives (Non-negative), d'où des thèmes additifs
    et lisibles. init="nndsvda" : initialisation déterministe, résultats stables.

    Args:
        X: matrice TF-IDF du train.
        k: nombre de thèmes.

    Returns:
        NMF: modèle entraîné (components_ = H).
    """
    return NMF(n_components=k, init="nndsvda", max_iter=500, random_state=RANDOM_STATE).fit(X)


def dominant_topic(W: np.ndarray) -> np.ndarray:
    """
    Thème dominant de chaque segment = colonne de W au plus grand poids.
    Un segment sans aucun mot du vocabulaire (W nul) reçoit le thème 0.
    """
    return W.argmax(axis=1)


# =============================================================================
# ÉTAPE 3 — LSA + KMeans : regroupement en clusters
# =============================================================================
def fit_lsa(X):
    """
    Réduit la matrice TF-IDF à N_SVD_COMPONENTS dimensions (LSA), puis normalise.

    Pourquoi réduire ? KMeans mesure des distances ; en des milliers de
    dimensions creuses, presque tous les segments sont « loin » les uns des
    autres. La SVD regroupe les mots qui apparaissent ensemble en dimensions
    « sémantiques » (Latent Semantic Analysis). La normalisation (norme 1)
    fait que la distance euclidienne se comporte comme la distance cosinus.

    Args:
        X: matrice TF-IDF du train.

    Returns:
        tuple: (pipeline SVD + normalisation entraîné, vecteurs LSA du train).
    """
    lsa = make_pipeline(TruncatedSVD(n_components=N_SVD_COMPONENTS, random_state=RANDOM_STATE),
                        Normalizer(copy=False))
    Z = lsa.fit_transform(X)
    return lsa, Z


def fit_kmeans(Z, k: int) -> KMeans:
    """
    KMeans à k clusters sur les vecteurs LSA.

    n_init=10 : l'algorithme est relancé 10 fois avec des centres de départ
    différents, et on garde la meilleure solution (moins sensible au hasard).

    Args:
        Z: vecteurs LSA du train.
        k: nombre de clusters.

    Returns:
        KMeans: modèle entraîné (labels_ = cluster de chaque segment du train).
    """
    return KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Z)


# =============================================================================
# ÉTAPE 4 — Mesures de qualité
# =============================================================================
def npmi_coherence(H: np.ndarray, X_binary, n_top: int = N_TOP_WORDS) -> np.ndarray:
    """
    Cohérence NPMI de chaque thème : ses mots principaux apparaissent-ils ensemble ?

    Pour deux mots i et j du top d'un thème :
        p(i), p(j) = part des segments contenant le mot
        p(i, j)    = part des segments contenant les deux
        NPMI(i, j) = log( p(i,j) / (p(i) p(j)) ) / -log p(i,j)
    NPMI vaut 1 si les deux mots apparaissent toujours ensemble, 0 s'ils sont
    indépendants, -1 s'ils ne se rencontrent jamais. La cohérence d'un thème est
    la moyenne sur toutes les paires de son top. Un thème cohérent (> 0.1 environ)
    est en général facile à interpréter pour un humain.

    Args:
        H: matrice thèmes x mots (nmf.components_).
        X_binary: matrice segments x mots, 1 si le mot est présent (train).
        n_top: nombre de mots par thème pris en compte.

    Returns:
        np.ndarray: une cohérence par thème.
    """
    n_docs = X_binary.shape[0]
    scores = []
    for topic in H:
        top = np.argsort(topic)[::-1][:n_top]
        D = X_binary[:, top]
        co = (D.T @ D).toarray() / n_docs             # p(i, j) ; diagonale = p(i)
        p = np.diag(co)
        values = []
        for a in range(n_top):
            for b in range(a + 1, n_top):
                if co[a, b] == 0:
                    values.append(-1.0)               # ne se rencontrent jamais
                else:
                    pmi = np.log(co[a, b] / (p[a] * p[b]))
                    values.append(pmi / -np.log(co[a, b]))
        scores.append(np.mean(values))
    return np.array(scores)


def single_label_mask(Y: np.ndarray) -> np.ndarray:
    """Segments qui ont exactement UNE catégorie (seuls utilisables pour ARI / NMI)."""
    return Y.sum(axis=1) == 1


def agreement_with_categories(assignments: np.ndarray, Y: np.ndarray) -> dict:
    """
    Mesure l'accord entre les groupes trouvés et les catégories des juristes.

    ARI et NMI comparent deux partitions (chaque segment dans un seul groupe).
    On se limite donc aux segments à une seule catégorie (environ la moitié).
        ARI (Adjusted Rand Index) : 1 = partitions identiques, 0 = accord dû au hasard.
        NMI (Normalized Mutual Information) : 1 = l'une permet de prédire l'autre
            parfaitement, 0 = aucune information commune.
    Ni l'une ni l'autre ne dépend des numéros donnés aux groupes : le thème 3
    n'a pas besoin de s'appeler « Data Retention » pour être compté juste.

    Args:
        assignments: groupe (thème dominant ou cluster) de chaque segment.
        Y: matrice multi-label (n_segments, 10).

    Returns:
        dict: ari, nmi et nombre de segments utilisés.
    """
    mask = single_label_mask(Y)
    truth = Y[mask].argmax(axis=1)
    return {"ari": adjusted_rand_score(truth, assignments[mask]),
            "nmi": normalized_mutual_info_score(truth, assignments[mask]),
            "n_single_label": int(mask.sum())}


def silhouette(Z, labels) -> float:
    """
    Score silhouette des clusters (cosinus) : sont-ils compacts et bien séparés ?
    Entre -1 et 1 ; proche de 0 = clusters qui se chevauchent (fréquent sur du texte).
    """
    return float(silhouette_score(Z, labels, metric="cosine", random_state=RANDOM_STATE))


# =============================================================================
# ÉTAPE 5 — Mots-clés et lien thème / catégorie
# =============================================================================
def top_words(weights: np.ndarray, vocabulary, n_top: int = N_TOP_WORDS) -> list:
    """
    Mots au plus grand poids pour chaque thème / cluster.

    Args:
        weights: matrice (n_groupes, n_mots) ; NMF : components_ ;
            KMeans : centres ramenés dans l'espace des mots par la SVD inverse.
        vocabulary: mots du vectoriseur, dans l'ordre des colonnes.
        n_top: nombre de mots.

    Returns:
        list: pour chaque groupe, la liste de ses n_top mots (du plus au moins important).
    """
    return [[vocabulary[i] for i in np.argsort(row)[::-1][:n_top]] for row in weights]


def kmeans_term_weights(kmeans: KMeans, lsa) -> np.ndarray:
    """
    Ramène les centres des clusters de l'espace LSA vers l'espace des mots
    (SVD inverse), pour lire les mots caractéristiques de chaque cluster.
    """
    svd = lsa.steps[0][1]
    return svd.inverse_transform(kmeans.cluster_centers_)


def group_category_table(assignments: np.ndarray, Y: np.ndarray, k: int) -> pd.DataFrame:
    """
    Pour chaque groupe, part de ses segments qui contiennent chaque catégorie.

    Utilise TOUS les segments (multi-label) : table[g, c] = P(catégorie c | groupe g).
    Ligne d'un groupe « pur » : une valeur proche de 100 %, les autres faibles.

    Args:
        assignments: groupe de chaque segment.
        Y: matrice multi-label.
        k: nombre de groupes.

    Returns:
        pd.DataFrame: (k groupes x 10 catégories), valeurs entre 0 et 1, plus la
        taille de chaque groupe et la catégorie la plus sur-représentée.
    """
    rows = []
    base = Y.mean(axis=0)                              # fréquence de chaque catégorie dans le train
    for g in range(k):
        members = Y[assignments == g]
        share = members.mean(axis=0) if len(members) else np.zeros(len(CATEGORIES))
        lift = np.divide(share, base, out=np.zeros_like(share, dtype=float), where=base > 0)
        # Catégorie qui nomme le groupe : la plus SUR-représentée (lift = P(c | g) / P(c)),
        # parmi celles présentes dans au moins MIN_SHARE des segments du groupe. Sans ce
        # minimum, une catégorie très rare (Do Not Track) l'emporterait avec quelques segments.
        eligible = np.where(share >= MIN_SHARE, lift, -1.0)
        best = int(np.argmax(eligible)) if eligible.max() > 0 else int(np.argmax(share))
        rows.append({**dict(zip(CATEGORIES, share)), "size": len(members),
                     "closest_category": CATEGORIES[best], "lift": float(lift[best])})
    return pd.DataFrame(rows)


# Part minimale d'une catégorie dans un groupe pour pouvoir lui donner son nom
MIN_SHARE = 0.2
