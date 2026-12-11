"""
models.py — Définition des modèles supervisés de l'étape 1
==========================================================

Rôle
----
Décrire, pour chaque modèle comparé, TOUT ce qui le définit :
    - la chaîne de traitement (Pipeline) : TF-IDF puis classifieur ;
    - la grille d'hyperparamètres explorée par GridSearchCV ;
    - le nom du paramètre class_weight (utilisé par l'ablation) ;
    - la façon d'obtenir des scores entre 0 et 1 pour chaque catégorie.

Les scripts train_supervised.py et analysis_supervised.py lisent ce fichier :
pour ajouter un modèle, il suffit d'ajouter une entrée dans MODELS.

Pourquoi un Pipeline ?
    Le TF-IDF apprend un vocabulaire et des poids IDF à partir des textes.
    Dans la validation croisée, il doit être recalculé sur les 4 folds
    d'entraînement uniquement, sans voir le fold de validation. Placé dans le
    Pipeline, c'est automatique ; calculé avant, le fold de validation
    influencerait le vocabulaire (fuite de données).

Multi-label
    Chaque segment peut avoir plusieurs catégories. Deux façons de faire :
    - OneVsRestClassifier : un classifieur binaire indépendant par catégorie
      (10 LogReg, 10 LinearSVC) ;
    - Random Forest : gère nativement plusieurs sorties (une forêt, 10 sorties).

Déroulé
-------
    Étape 1 : TF-IDF commun
    Étape 2 : les trois modèles et leurs grilles
    Étape 3 : registre MODELS
    Étape 4 : scores entre 0 et 1 pour chaque catégorie

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import supervised_config  # noqa: F401  (donne accès à 0_data_preparation)
from supervised_config import RANDOM_STATE


# =============================================================================
# ÉTAPE 1 — TF-IDF commun à tous les modèles
# =============================================================================
def make_tfidf() -> TfidfVectorizer:
    """
    Vectoriseur TF-IDF : transforme chaque segment en vecteur de poids de n-grammes.

    Réglages fixes (repris du Lab 2) :
        lowercase=True     : "Cookies" et "cookies" sont le même mot
        sublinear_tf=True  : un mot répété 10 fois ne compte pas 10 fois plus
                             (on prend 1 + log(tf)), utile pour les longs segments
    Réglages explorés par la grille (préfixe "tfidf__") :
        ngram_range        : (1, 1) = mots seuls ; (1, 2) = mots + paires de mots
                             ("third party", "opt out" ont un sens à deux mots)
        min_df             : un n-gramme doit apparaître dans au moins min_df segments
                             (enlève les fautes de frappe et les noms propres uniques)

    Returns:
        TfidfVectorizer: vectoriseur non entraîné.
    """
    return TfidfVectorizer(lowercase=True, sublinear_tf=True)


# Grille TF-IDF partagée par les trois modèles
TFIDF_GRID = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "tfidf__min_df": [1, 2],
}


# =============================================================================
# ÉTAPE 2 — Les trois modèles
# =============================================================================
# --- 2.1 Régression logistique ----------------------------------------------
def make_logreg() -> Pipeline:
    """
    TF-IDF + une régression logistique par catégorie (One-vs-Rest).

    Modèle linéaire probabiliste : donne directement une probabilité par
    catégorie. Ses coefficients sont lisibles (un poids par n-gramme), ce qui
    sert à l'analyse des mots discriminants.
    solver="liblinear" : rapide et stable sur des données creuses de cette taille.

    Hyperparamètres explorés :
        C            : inverse de la régularisation. Petit C = modèle plus simple
                       (poids proches de 0) ; grand C = colle davantage au train.
        class_weight : None = chaque segment compte pareil ;
                       "balanced" = les exemples positifs d'une catégorie rare
                       pèsent plus, pour qu'elle ne soit pas ignorée.
    """
    clf = OneVsRestClassifier(LogisticRegression(solver="liblinear", max_iter=2000,
                                                 random_state=RANDOM_STATE))
    return Pipeline([("tfidf", make_tfidf()), ("clf", clf)])


LOGREG_GRID = {
    **TFIDF_GRID,
    "clf__estimator__C": [0.1, 1, 10, 100],
    "clf__estimator__class_weight": [None, "balanced"],
}


# --- 2.2 SVM linéaire ---------------------------------------------------------
def make_linear_svc() -> Pipeline:
    """
    TF-IDF + un SVM linéaire par catégorie (One-vs-Rest).

    Cherche la frontière qui sépare le mieux positifs et négatifs avec la plus
    grande marge. Référence classique de la classification de texte, et
    baseline de l'article d'origine d'OPP-115 (Wilson et al., 2016).
    Il ne donne pas de probabilité mais un score de décision (voir étape 4).

    Hyperparamètres explorés : C et class_weight (même sens que pour la LogReg).
    """
    clf = OneVsRestClassifier(LinearSVC(max_iter=5000, random_state=RANDOM_STATE))
    return Pipeline([("tfidf", make_tfidf()), ("clf", clf)])


LINEAR_SVC_GRID = {
    **TFIDF_GRID,
    "clf__estimator__C": [0.01, 0.1, 1, 10],
    "clf__estimator__class_weight": [None, "balanced"],
}


# --- 2.3 Random Forest ---------------------------------------------------------
def make_random_forest() -> Pipeline:
    """
    TF-IDF + forêt aléatoire multi-sorties.

    Modèle NON linéaire : 300 arbres de décision, chacun entraîné sur un tirage
    des segments et ne regardant qu'une partie des n-grammes à chaque nœud.
    Sert de point de comparaison linéaire / non linéaire : sur des vecteurs TF-IDF
    très creux (des milliers de dimensions, peu de valeurs non nulles), les
    modèles linéaires sont souvent meilleurs.
    n_jobs=1 : c'est GridSearchCV qui parallélise (sinon trop de processus).

    Hyperparamètres explorés :
        min_samples_leaf : nombre minimal de segments par feuille (1 = arbres très
                           profonds ; 2 = un peu plus régularisé)
        class_weight     : None ou "balanced_subsample" (rééquilibrage recalculé
                           sur le tirage de chaque arbre)
    """
    clf = RandomForestClassifier(n_estimators=300, max_features="sqrt", n_jobs=1,
                                 random_state=RANDOM_STATE)
    return Pipeline([("tfidf", make_tfidf()), ("clf", clf)])


RANDOM_FOREST_GRID = {
    **TFIDF_GRID,
    "clf__min_samples_leaf": [1, 2],
    "clf__class_weight": [None, "balanced_subsample"],
}


# =============================================================================
# ÉTAPE 3 — Registre des modèles
# =============================================================================
@dataclass
class ModelSpec:
    """
    Tout ce qu'il faut savoir sur un modèle pour l'entraîner, l'évaluer et l'analyser.

    Attributes:
        name: identifiant court (noms de fichiers, results.csv : "tfidf_<name>").
        label: nom lisible pour les figures.
        build: fonction qui crée le Pipeline non entraîné.
        param_grid: grille d'hyperparamètres pour GridSearchCV.
        class_weight_param: nom du paramètre class_weight dans le Pipeline (ablation).
        balanced_value: valeur « rééquilibrée » de class_weight pour ce modèle.
        has_proba: True si le modèle donne de vraies probabilités (predict_proba).
    """
    name: str
    label: str
    build: Callable[[], Pipeline]
    param_grid: dict = field(default_factory=dict)
    class_weight_param: str = "clf__estimator__class_weight"
    balanced_value: str = "balanced"
    has_proba: bool = True

    @property
    def result_name(self) -> str:
        """Nom du modèle dans results.csv."""
        return f"tfidf_{self.name}"


MODELS = {
    "logreg": ModelSpec("logreg", "TF-IDF + LogReg", make_logreg, LOGREG_GRID),
    "linear_svc": ModelSpec("linear_svc", "TF-IDF + LinearSVC", make_linear_svc, LINEAR_SVC_GRID,
                            has_proba=False),
    "random_forest": ModelSpec("random_forest", "TF-IDF + Random Forest", make_random_forest,
                               RANDOM_FOREST_GRID, class_weight_param="clf__class_weight",
                               balanced_value="balanced_subsample"),
}


def grid_size(spec: ModelSpec) -> int:
    """Nombre de combinaisons d'hyperparamètres de la grille d'un modèle."""
    return int(np.prod([len(values) for values in spec.param_grid.values()]))


# =============================================================================
# ÉTAPE 4 — Scores entre 0 et 1 pour chaque catégorie
# =============================================================================
def predict_scores(spec: ModelSpec, pipeline: Pipeline, X) -> np.ndarray:
    """
    Renvoie un score entre 0 et 1 par segment et par catégorie, forme (n, 10).

    evaluation.py règle ensuite un seuil par catégorie sur ces scores.
    Trois cas :
        - LogReg (OneVsRest) : predict_proba renvoie directement (n, 10).
        - Random Forest multi-sorties : predict_proba renvoie une LISTE de 10
          tableaux (n, 2) = [P(non), P(oui)] ; on garde la colonne P(oui).
        - LinearSVC : pas de probabilité, mais un score de décision (distance
          signée à la frontière, 0 = frontière). On le passe dans une sigmoïde
          1 / (1 + exp(-score)) pour le ramener entre 0 et 1. Ce n'est PAS une
          probabilité calibrée, mais l'ordre des segments est conservé, ce qui
          suffit pour régler un seuil (0.5 correspond à la frontière du SVM).

    Args:
        spec: description du modèle.
        pipeline: Pipeline entraîné.
        X: textes à scorer.

    Returns:
        np.ndarray: scores de forme (n_segments, 10).
    """
    if not spec.has_proba:
        decision = pipeline.decision_function(X)
        return 1.0 / (1.0 + np.exp(-decision))

    proba = pipeline.predict_proba(X)
    if isinstance(proba, list):                       # cas Random Forest multi-sorties
        return np.column_stack([p[:, 1] for p in proba])
    return proba                                      # cas OneVsRest
