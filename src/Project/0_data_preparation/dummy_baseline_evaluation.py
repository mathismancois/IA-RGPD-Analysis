"""
dummy_baseline_evaluation.py — Baselines naïves
=========================================================================

Rôle
----
Mesurer ce qu'obtient un modèle aléatoire de texte. La référence minimale.

Deux baselines (DummyClassifier de scikit-learn) :
    most_frequent : pour chaque catégorie, prédit toujours la valeur la plus fréquente du train.
    stratified    : pour chaque catégorie, tire au hasard avec fréquence du dataset.

Déroulé
-------
    Étape 1 : charger le split sauvegardé
    Étape 2 : entraîner chaque baseline sur le train
    Étape 3 : évaluer sur validation et test avec evaluation.py

Utilisation
-----------
    python dummy_baseline_evaluation.py

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""

# =============================================================================
# IMPORTS
# =============================================================================
from sklearn.dummy import DummyClassifier

from config import SEED
from evaluation import evaluate
from train_test_policies_splitting import get_xy, load_split

# =============================================================================
# FONCTION
# =============================================================================

STRATEGIES = ("most_frequent", "stratified")

def dummy_baseline_evaluation(X_train, Y_train, X_eval, Y_eval, strategy: str, split: str,
                              seed: int = SEED, save: bool = True, verbose: bool = True) -> dict:
    """
    Entraîne une baseline naïve et l'évalue sur un ensemble.

    Args:
        X_train, Y_train: textes et matrice multi-label du train.
        X_eval, Y_eval: textes et matrice multi-label de l'ensemble évalué.
        strategy: "most_frequent" ou "stratified".
        split: nom de l'ensemble évalué ("val" ou "test"), pour results.csv.
        seed: graine du tirage aléatoire (stratégie "stratified").
        save: ajouter le résultat à results.csv.
        verbose: afficher le rapport.

    Returns:
        dict: ligne de résultats renvoyée par evaluation.evaluate().
    """

    # Étape 2 : « entraînement » = mémoriser la fréquence de chaque catégorie
    dummy = DummyClassifier(strategy=strategy, random_state=seed).fit(X_train, Y_train)

    # Étape 3 : prédiction et évaluation commune
    Y_pred = dummy.predict(X_eval)
    return evaluate(Y_eval, Y_pred, model_name=f"dummy_{strategy}", step="1_baseline", split=split,
                    params={"strategy": strategy}, seed=seed, save=save, verbose=verbose)


if __name__ == "__main__":
    # Étape 1 : le même split que toutes les autres étapes
    train, val, test = load_split()
    X_train, Y_train = get_xy(train)
    X_val, Y_val = get_xy(val)
    X_test, Y_test = get_xy(test)

    # Étapes 2 et 3 : chaque baseline, sur la validation puis sur le test
    for strategy in STRATEGIES:
        for split_name, X_eval, Y_eval in (("val", X_val, Y_val), ("test", X_test, Y_test)):
            dummy_baseline_evaluation(X_train, Y_train, X_eval, Y_eval, strategy, split_name)
