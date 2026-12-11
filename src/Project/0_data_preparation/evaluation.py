"""
evaluation.py — Évaluation commune
================================================================

Rôle
----
Évaluer TOUS les modèles avec exactement le même code

Rappel : la tâche est MULTI-LABEL
    Un segment peut avoir plusieurs catégories. Les étiquettes et les prédictions
    sont donc des matrices binaires de forme (n_segments, 10), colonnes dans
    l'ordre de config.CATEGORIES :
        Y[i, k] = 1  si le segment i contient la catégorie k, sinon 0.

Métriques calculées
-------------------
    macro_f1      moyenne des F1 des 10 catégories, chacune compte pareil
                  -> métrique PRINCIPALE : les catégories rares (Do Not Track)
                     pèsent autant que les fréquentes
    micro_f1      F1 calculée sur toutes les décisions (segment, catégorie) mises
                  ensemble -> dominée par les catégories fréquentes
    weighted_f1   moyenne des F1 pondérée par le nombre de segments de chaque catégorie
    samples_f1    F1 calculée segment par segment, puis moyennée
    exact_match   part des segments dont TOUTES les catégories sont correctes (strict)
    hamming_loss  part des décisions (segment, catégorie) fausses (plus bas = mieux)
    f1_<catégorie>, precision_<catégorie>, recall_<catégorie> : détail par catégorie

Règle validation / test
-----------------------
    - Les seuils de décision (et tous les autres choix) se règlent sur la VALIDATION.
    - Le TEST ne sert qu'une fois, à la fin, pour le chiffre final du modèle.
    evaluate_with_validation() applique cette règle automatiquement.

Organisation du fichier
-----------------------
    Étape 1 : imports et constantes
    Étape 2 : vérification des entrées
    Étape 3 : seuils de décision (probabilités -> 0/1)
    Étape 4 : calcul des métriques
    Étape 5 : affichage et enregistrement des résultats
    Étape 6 : fonctions principales à appeler depuis les autres étapes
    Étape 7 : relecture des résultats (pour l'étape 6 du projet)
    Étape 8 : auto-test (python evaluation.py)

Utilisation typique (à la fin de chaque étape du projet)
--------------------------------------------------------
    from evaluation import evaluate_with_validation

    # P_val, P_test : probabilités prédites, forme (n_segments, 10), valeurs entre 0 et 1
    #   - scikit-learn : np.column_stack([p[:, 1] for p in clf.predict_proba(X)])
    #                    ou clf.predict_proba(X) avec OneVsRestClassifier
    #   - PyTorch     : torch.sigmoid(logits).numpy()
    scores = evaluate_with_validation(
        Y_val, P_val, Y_test, P_test,
        model_name="tfidf_logreg",
        step="1_baseline",
        params={"C": 1.0, "ngram_range": "1-2", "class_weight": "balanced"},
    )

    # Si le modèle donne directement des 0/1 (pas de probabilités) :
    from evaluation import evaluate
    evaluate(Y_test, Y_pred, model_name="dummy_prior", step="1_baseline", split="test")

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""


# =============================================================================
# ÉTAPE 1 — Imports et constantes
# =============================================================================
import json
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, hamming_loss,
                             precision_recall_fscore_support)

from config import CATEGORIES, RESULTS_CSV, SEED

# Seuils testés pour chaque catégorie lors du réglage sur la validation :
THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)

# Seuil par défaut :
DEFAULT_THRESHOLD = 0.5


# =============================================================================
# ÉTAPE 2 — Vérification des entrées
# =============================================================================
def _as_matrix(Y, name: str, categories=CATEGORIES) -> np.ndarray:
    """
    Convertit Y en matrice NumPy 2D et vérifie sa forme.

    Args:
        Y: étiquettes ou prédictions, forme (n_segments, n_categories) ou (n_segments,).
        name: nom de la variable, pour un message d'erreur clair.
        categories: liste des catégories attendues (une par colonne).

    Returns:
        np.ndarray: matrice de forme (n_segments, len(categories)).

    Raises:
        ValueError: si le nombre de colonnes ne correspond pas aux catégories.
    """

    Y = np.asarray(Y)
    if Y.ndim == 1:                       # cas binaire : (n,) -> (n, 1)
        Y = Y.reshape(-1, 1)
    if Y.shape[1] != len(categories):
        raise ValueError(f"{name} a {Y.shape[1]} colonnes, mais {len(categories)} catégories "
                         f"sont attendues. Pour évaluer une seule catégorie, passer "
                         f"categories=[\"Nom de la catégorie\"].")
    return Y


def _check_binary(Y: np.ndarray, name: str):
    """Vérifie qu'une matrice ne contient que des 0 et des 1 (prédictions finales)."""
    values = np.unique(Y)
    if not np.isin(values, [0, 1]).all():
        raise ValueError(f"{name} doit contenir uniquement des 0 et des 1, trouvé : {values[:10]}. "
                         "Pour des probabilités, utiliser evaluate_with_validation() "
                         "ou apply_thresholds() d'abord.")


# =============================================================================
# ÉTAPE 3 — Seuils de décision
# =============================================================================
# Un modèle multi-label donne, pour chaque segment et chaque catégorie, une
# probabilité entre 0 et 1. Pour décider « oui/non », on compare à un seuil.
#
# Pourquoi un seuil PAR catégorie, et pas 0.5 partout ?
#   Pour une catégorie rare (Do Not Track, 0.8 % des segments), le modèle donne
#   rarement une probabilité au-dessus de 0.5 : avec 0.5, il ne prédit presque
#   jamais la catégorie et sa F1 s'effondre. Baisser le seuil de cette catégorie
#   (par ex. 0.2) améliore souvent beaucoup sa F1, donc la macro-F1.
#
# Le seuil de chaque catégorie est choisi sur la VALIDATION

def tune_thresholds(Y_val, P_val, categories=CATEGORIES, grid=THRESHOLD_GRID) -> np.ndarray:
    """
    Choisit, pour chaque catégorie, le seuil qui maximise sa F1 sur la validation.

    Étapes :
        1. Pour chaque catégorie k, on teste tous les seuils de la grille.
        2. Pour chaque seuil, on prédit 1 si P_val[:, k] >= seuil, puis on calcule la F1.
        3. On garde le seuil qui donne la meilleure F1 (le plus petit en cas d'égalité).
        4. Si la catégorie n'a aucun exemple positif en validation, on garde 0.5.

    Args:
        Y_val: vraies étiquettes de la validation, forme (n_val, n_categories), valeurs 0/1.
        P_val: probabilités prédites sur la validation, même forme, valeurs entre 0 et 1.
        categories: noms des catégories (un par colonne).
        grid: seuils à tester.

    Returns:
        np.ndarray: un seuil par catégorie, forme (n_categories,).
    """
    Y_val = _as_matrix(Y_val, "Y_val", categories)
    P_val = _as_matrix(P_val, "P_val", categories)

    thresholds = np.full(len(categories), DEFAULT_THRESHOLD)
    for k in range(len(categories)):
        # Étape 4 : aucun positif -> la F1 vaut 0 pour tous les seuils, on ne peut rien régler
        if Y_val[:, k].sum() == 0:
            continue
        # Étapes 1 et 2 : F1 de la catégorie k pour chaque seuil de la grille
        f1_per_threshold = [
            f1_score(Y_val[:, k], (P_val[:, k] >= t).astype(int), zero_division=0)
            for t in grid
        ]
        # Étape 3 : meilleur seuil (np.argmax renvoie le premier maximum = le plus petit seuil)
        thresholds[k] = grid[int(np.argmax(f1_per_threshold))]
    return thresholds


def apply_thresholds(P, thresholds) -> np.ndarray:
    """
    Transforme des probabilités en prédictions 0/1 avec un seuil par catégorie.

    Args:
        P: probabilités, forme (n_segments, n_categories).
        thresholds: un seuil par catégorie (n_categories,), ou un seul nombre pour toutes.

    Returns:
        np.ndarray: prédictions 0/1, même forme que P.
    """
    P = np.asarray(P)
    if P.ndim == 1:
        P = P.reshape(-1, 1)
    # La comparaison se fait colonne par colonne grâce au broadcasting NumPy :
    # P (n, 10) >= thresholds (10,)  ->  (n, 10)
    return (P >= np.asarray(thresholds)).astype(int)


# =============================================================================
# ÉTAPE 4 — Calcul des métriques
# =============================================================================
def compute_metrics(Y_true, Y_pred, categories=CATEGORIES) -> dict:
    """
    Calcule toutes les métriques globales et par catégorie.

    zero_division=0 : si une catégorie n'est jamais prédite (ou jamais présente),
    sa précision/rappel vaut 0 au lieu de lever un avertissement.

    Args:
        Y_true: vraies étiquettes, forme (n_segments, n_categories), valeurs 0/1.
        Y_pred: prédictions, même forme, valeurs 0/1.
        categories: noms des catégories (un par colonne).

    Returns:
        dict: métriques globales (macro_f1, micro_f1, ...) puis, pour chaque
        catégorie, f1_<cat>, precision_<cat>, recall_<cat> et support_<cat>
        (nombre de segments qui ont vraiment cette catégorie).
    """
    Y_true = _as_matrix(Y_true, "Y_true", categories)
    Y_pred = _as_matrix(Y_pred, "Y_pred", categories)
    if Y_true.shape != Y_pred.shape:
        raise ValueError(f"Formes différentes : Y_true {Y_true.shape}, Y_pred {Y_pred.shape}")
    _check_binary(Y_true, "Y_true")
    _check_binary(Y_pred, "Y_pred")

    # --- 4.1 Métriques globales ----------------------------------------------
    if Y_true.shape[1] > 1:
        # Cas multi-label (10 catégories) : cas normal du projet
        metrics = {
            "n_samples": int(Y_true.shape[0]),
            "macro_f1": f1_score(Y_true, Y_pred, average="macro", zero_division=0),
            "micro_f1": f1_score(Y_true, Y_pred, average="micro", zero_division=0),
            "weighted_f1": f1_score(Y_true, Y_pred, average="weighted", zero_division=0),
            "samples_f1": f1_score(Y_true, Y_pred, average="samples", zero_division=0),
            "exact_match": accuracy_score(Y_true, Y_pred),   # toutes les catégories du segment justes
            "hamming_loss": hamming_loss(Y_true, Y_pred),
        }
        y_true_cls, y_pred_cls, labels = Y_true, Y_pred, None
    else:
        # Cas binaire (une seule catégorie, ex. l'ancien « First Party Collection/Use ») :
        # scikit-learn le traite comme une classification binaire classique. On calcule la
        # F1 de la classe positive (1) ; macro/micro/weighted se confondent avec elle.
        # samples_f1 n'a pas de sens avec une seule catégorie -> NaN.
        y_true_cls, y_pred_cls, labels = Y_true[:, 0], Y_pred[:, 0], [1]
        f1_pos = f1_score(y_true_cls, y_pred_cls, zero_division=0)
        metrics = {
            "n_samples": int(Y_true.shape[0]),
            "macro_f1": f1_pos,
            "micro_f1": f1_pos,
            "weighted_f1": f1_pos,
            "samples_f1": float("nan"),
            "exact_match": accuracy_score(y_true_cls, y_pred_cls),
            "hamming_loss": hamming_loss(y_true_cls, y_pred_cls),
        }

    # --- 4.2 Détail par catégorie --------------------------------------------
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_cls, y_pred_cls, average=None, labels=labels, zero_division=0
    )
    for k, cat in enumerate(categories):
        metrics[f"f1_{cat}"] = f1[k]
        metrics[f"precision_{cat}"] = precision[k]
        metrics[f"recall_{cat}"] = recall[k]
        metrics[f"support_{cat}"] = int(support[k])

    # Conversion des types NumPy en float Python (affichage et CSV plus propres)
    return {key: (float(v) if isinstance(v, (np.floating, float)) else v) for key, v in metrics.items()}


def per_class_table(metrics: dict, categories=CATEGORIES) -> pd.DataFrame:
    """
    Met le détail par catégorie sous forme de tableau (une ligne par catégorie).

    Args:
        metrics: dictionnaire renvoyé par compute_metrics().
        categories: noms des catégories.

    Returns:
        pd.DataFrame: colonnes precision, recall, f1, support, triées par support décroissant.
    """
    table = pd.DataFrame({
        "precision": [metrics[f"precision_{c}"] for c in categories],
        "recall": [metrics[f"recall_{c}"] for c in categories],
        "f1": [metrics[f"f1_{c}"] for c in categories],
        "support": [metrics[f"support_{c}"] for c in categories],
    }, index=categories)
    return table.sort_values("support", ascending=False)


# =============================================================================
# ÉTAPE 5 — Affichage et enregistrement des résultats
# =============================================================================
def print_report(metrics: dict, title: str = "", categories=CATEGORIES):
    """Affiche les métriques globales puis le tableau par catégorie."""
    print(f"\n=== {title} ===" if title else "")
    print(f"    macro-F1 {metrics['macro_f1']:.3f} | micro-F1 {metrics['micro_f1']:.3f} | "
          f"exact match {metrics['exact_match']:.3f} | hamming loss {metrics['hamming_loss']:.3f} "
          f"({metrics['n_samples']} segments)")
    print(per_class_table(metrics, categories).round(3).to_string())


def save_results(row: dict, results_csv=RESULTS_CSV):
    """
    Ajoute une ligne au fichier de résultats partagé.

    Étapes :
        1. Crée le dossier results/ s'il n'existe pas.
        2. Si le fichier existe déjà, relit les lignes précédentes.
        3. Ajoute la nouvelle ligne (pd.concat gère les colonnes nouvelles ou manquantes).
        4. Réécrit le fichier complet.

    Args:
        row: dictionnaire d'une ligne (métadonnées + métriques).
        results_csv: chemin du fichier de résultats.
    """
    results_csv.parent.mkdir(parents=True, exist_ok=True)
    new_row = pd.DataFrame([row])
    if results_csv.exists():
        new_row = pd.concat([pd.read_csv(results_csv), new_row], ignore_index=True)
    new_row.to_csv(results_csv, index=False, encoding="utf-8")


# =============================================================================
# ÉTAPE 6 — Fonctions principales, à appeler à la fin de chaque étape du projet
# =============================================================================
def evaluate(Y_true, Y_pred, model_name: str, step: str, split: str = "test",
             params: dict = None, thresholds=None, seed: int = SEED, notes: str = "",
             categories=CATEGORIES, save: bool = True, verbose: bool = True,
             results_csv=RESULTS_CSV) -> dict:
    """
    Évalue des prédictions 0/1 et enregistre le résultat dans results.csv.

    Étapes :
        1. Calcul des métriques (compute_metrics).
        2. Ajout des métadonnées : date, étape, modèle, ensemble, seed, hyperparamètres.
        3. Affichage (si verbose) et enregistrement (si save).

    Args:
        Y_true: vraies étiquettes, forme (n_segments, n_categories), valeurs 0/1.
        Y_pred: prédictions du modèle, même forme, valeurs 0/1.
        model_name: nom court du modèle (ex. "tfidf_logreg", "privbert").
        step: étape du projet (ex. "1_baseline", "3_cnn", "4_bert", "5_llm").
        split: ensemble évalué : "val" ou "test".
        params: hyperparamètres du modèle (dictionnaire), enregistrés en JSON.
        thresholds: seuils utilisés pour obtenir Y_pred (enregistrés en JSON), si applicable.
        seed: seed de l'expérience.
        notes: commentaire libre (ex. "prompt v2", "3 epochs").
        categories: noms des catégories (un par colonne).
        save: si True, ajoute une ligne à results.csv.
        verbose: si True, affiche le rapport.
        results_csv: chemin du fichier de résultats.

    Returns:
        dict: la ligne enregistrée (métadonnées + toutes les métriques).
    """
    # Étape 1 : métriques
    metrics = compute_metrics(Y_true, Y_pred, categories)

    # Étape 2 : métadonnées (permettent de retrouver et reproduire l'expérience)
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "step": step,
        "model": model_name,
        "split": split,
        "seed": seed,
        **metrics,
        "params": json.dumps(params or {}, ensure_ascii=False, default=str),
        "thresholds": json.dumps(None if thresholds is None
                                 else [float(t) for t in np.atleast_1d(thresholds)]),
        "notes": notes,
    }

    # Étape 3 : affichage et enregistrement
    if verbose:
        print_report(metrics, f"{step} | {model_name} | {split}", categories)
    if save:
        save_results(row, results_csv)
    return row


def evaluate_with_validation(Y_val, P_val, Y_test, P_test, model_name: str, step: str,
                             params: dict = None, tune: bool = True, seed: int = SEED,
                             notes: str = "", categories=CATEGORIES, save: bool = True,
                             verbose: bool = True, results_csv=RESULTS_CSV) -> dict:
    """
    Évaluation complète d'un modèle qui donne des probabilités.

    C'est la fonction à appeler à la fin de chaque étape. Elle applique la règle
    « on règle sur la validation, on mesure sur le test ».

    Étapes :
        1. Règle un seuil par catégorie sur la validation (ou 0.5 partout si tune=False).
        2. Évalue la validation avec ces seuils -> une ligne split="val" dans results.csv.
        3. Applique les MÊMES seuils au test -> une ligne split="test" dans results.csv.

    Args:
        Y_val, P_val: étiquettes et probabilités de la validation, forme (n_val, n_categories).
        Y_test, P_test: étiquettes et probabilités du test, forme (n_test, n_categories).
        model_name, step, params, seed, notes, categories, save, verbose, results_csv:
            voir evaluate().
        tune: si False, seuil 0.5 pour toutes les catégories (utile pour comparer
            l'effet du réglage des seuils).

    Returns:
        dict: {"thresholds": seuils utilisés, "val": ligne de la validation,
               "test": ligne du test}.
    """
    # Étape 1 : seuils réglés sur la validation uniquement
    if tune:
        thresholds = tune_thresholds(Y_val, P_val, categories)
    else:
        thresholds = np.full(len(categories), DEFAULT_THRESHOLD)
    notes = f"{notes} | seuils {'réglés sur val' if tune else '0.5 fixes'}".strip(" |")

    common = dict(model_name=model_name, step=step, params=params, thresholds=thresholds,
                  seed=seed, notes=notes, categories=categories, save=save,
                  verbose=verbose, results_csv=results_csv)

    # Étapes 2 et 3 : mêmes seuils pour la validation et le test
    val_row = evaluate(Y_val, apply_thresholds(P_val, thresholds), split="val", **common)
    test_row = evaluate(Y_test, apply_thresholds(P_test, thresholds), split="test", **common)

    if verbose:
        print("    Seuils : " + ", ".join(f"{c[:18]} {t:.2f}" for c, t in zip(categories, thresholds)))
    return {"thresholds": thresholds, "val": val_row, "test": test_row}


# =============================================================================
# ÉTAPE 7 — Relecture des résultats (pour comparer les modèles à l'étape 6)
# =============================================================================
def load_results(split: str = None, step: str = None, results_csv=RESULTS_CSV) -> pd.DataFrame:
    """
    Relit results.csv, avec filtres optionnels.

    Exemple, tableau récapitulatif des modèles sur le test :
        load_results(split="test")[["step", "model", "macro_f1", "micro_f1"]]

    Args:
        split: garder seulement "val" ou "test" (None = tout).
        step: garder seulement une étape, ex. "1_baseline" (None = tout).
        results_csv: chemin du fichier de résultats.

    Returns:
        pd.DataFrame: une ligne par évaluation enregistrée.
    """
    if not results_csv.exists():
        raise FileNotFoundError(f"{results_csv} n'existe pas encore : aucun modèle évalué.")
    df = pd.read_csv(results_csv)
    if split:
        df = df[df["split"] == split]
    if step:
        df = df[df["step"] == step]
    return df.reset_index(drop=True)


# =============================================================================
# ÉTAPE 8 — Auto-test : python evaluation.py
# =============================================================================
# Vérifie le module sur des données fabriquées, dont on connaît le résultat.
# N'écrit rien dans results.csv (save=False).
if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    n = 400
    # Étiquettes aléatoires, avec des catégories de fréquences différentes (1 % à 45 %)
    freqs = np.linspace(0.01, 0.45, len(CATEGORIES))
    Y = (rng.random((n, len(CATEGORIES))) < freqs).astype(int)

    # Test 1 : prédictions parfaites -> toutes les F1 valent 1
    m = compute_metrics(Y, Y)
    assert m["macro_f1"] == 1.0 and m["exact_match"] == 1.0 and m["hamming_loss"] == 0.0
    print("[OK] prédictions parfaites : macro-F1 = 1, exact match = 1, hamming loss = 0")

    # Test 2 : ne jamais rien prédire -> F1 nulle partout
    m = compute_metrics(Y, np.zeros_like(Y))
    assert m["macro_f1"] == 0.0
    print("[OK] aucune prédiction : macro-F1 = 0")

    # Test 3 : un modèle bruité mais informatif, avec des probabilités « timides »
    # (centrées sous 0.5) : le réglage des seuils sur la validation doit améliorer la macro-F1
    P = np.clip(0.35 * Y + rng.normal(0.15, 0.12, Y.shape), 0, 1)
    half = n // 2
    fixed = evaluate_with_validation(Y[:half], P[:half], Y[half:], P[half:], "demo", "selftest",
                                     tune=False, save=False, verbose=False)
    tuned = evaluate_with_validation(Y[:half], P[:half], Y[half:], P[half:], "demo", "selftest",
                                     tune=True, save=False, verbose=False)
    assert tuned["test"]["macro_f1"] > fixed["test"]["macro_f1"]
    print(f"[OK] seuils réglés sur la validation : macro-F1 test "
          f"{fixed['test']['macro_f1']:.3f} (seuil 0.5) -> {tuned['test']['macro_f1']:.3f} (seuils réglés)")

    # Test 4 : cas binaire (une seule catégorie)
    m = compute_metrics(Y[:, 0], Y[:, 0], categories=[CATEGORIES[0]])
    assert m["macro_f1"] == 1.0
    print("[OK] cas binaire (une catégorie) accepté")

    print("\nModule evaluation.py opérationnel.")
