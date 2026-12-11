"""
train_supervised.py — Étape 1 : entraînement et évaluation des modèles supervisés
==================================================================================

Question de l'étape
-------------------
Jusqu'où va un modèle simple, basé sur les mots (TF-IDF), pour reconnaître les
10 catégories de pratiques d'OPP-115 ? Le résultat sert de référence à battre
pour les modèles des étapes suivantes (CNN, BERT, LLM).

Déroulé
-------
    Étape 1 : charger le split sauvegardé à l'étape 0 (train / val / test)
    Étape 2 : baselines Dummy (plancher : modèles qui ne lisent pas le texte)
    Étape 3 : pour chaque modèle (LogReg, LinearSVC, Random Forest),
              recherche d'hyperparamètres : GridSearchCV + GroupKFold sur le train
    Étape 4 : évaluation du meilleur modèle : seuils réglés sur la validation,
              mesure finale sur le test, enregistrement dans results.csv
    Étape 5 : ablation : effet séparé de class_weight et du réglage des seuils
    Étape 6 : résumé de l'étape

Règles respectées
-----------------
    - Le test n'est utilisé qu'à l'étape 4, une fois les choix faits.
    - La validation croisée se fait PAR POLITIQUE (GroupKFold, groups = policy) :
      un fold ne contient jamais une partie d'une politique dont l'autre partie
      sert à l'entraînement.
    - Le TF-IDF est dans le Pipeline : il est réappris sur chaque fold.
    - La recherche choisit les hyperparamètres avec la macro-F1 au seuil par
      défaut ; les seuils par catégorie sont réglés APRÈS, sur la validation.

Sorties
-------
    results/results.csv                              lignes "1_baseline" et "1_ablation"
    results/1_supervised/cv_results/<modèle>.csv     toutes les combinaisons testées
    results/1_supervised/predictions/<modèle>.npz    scores val/test + seuils (pour l'analyse)
    results/1_supervised/models/<modèle>.joblib      modèles linéaires entraînés
    results/1_supervised/ablation.csv                tableau de l'ablation
    results/1_supervised/summary.json                meilleurs hyperparamètres, temps

Utilisation
-----------
    python train_supervised.py                         # tout (≈ 5 à 15 min selon le CPU)
    python train_supervised.py --models logreg linear_svc   # sans Random Forest (≈ 1 min)
    python train_supervised.py --skip_ablation --skip_dummy

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""

# =============================================================================
# IMPORTS
# =============================================================================
import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, GroupKFold

import supervised_config  # noqa: F401  (doit être importé avant les modules de l'étape 0)
from dummy_baseline_evaluation import STRATEGIES, dummy_baseline_evaluation
from evaluation import evaluate_with_validation
from models import MODELS, ModelSpec, grid_size, predict_scores
from supervised_config import (ABLATION_STEP_NAME, CV_DIR, CV_SCORING, MODELS_DIR, N_FOLDS,
                               N_JOBS, OUTPUT_DIR, PREDICTIONS_DIR, RANDOM_STATE, STEP_NAME)
from train_test_policies_splitting import get_xy, load_split


# =============================================================================
# ÉTAPE 1 — Chargement des données
# =============================================================================
def load_data() -> dict:
    """
    Recharge le split de l'étape 0 et prépare entrées / sorties.

    Returns:
        dict: les DataFrames (train, val, test), les textes X_*, les matrices
        multi-label Y_* (n, 10) et les groupes du train (nom de la politique de
        chaque segment), nécessaires à GroupKFold.
    """
    train, val, test = load_split()
    data = {"train": train, "val": val, "test": test}
    for name, df in data.copy().items():
        data[f"X_{name}"], data[f"Y_{name}"] = get_xy(df)
    data["groups_train"] = train["policy"].to_numpy()
    print(f"[1] Train {len(train)} segments ({train['policy'].nunique()} politiques) | "
          f"val {len(val)} | test {len(test)}")
    return data


# =============================================================================
# ÉTAPE 2 — Baselines Dummy
# =============================================================================
def run_dummy_baselines(data: dict):
    """
    Évalue les deux baselines qui ne lisent pas le texte (plancher de performance).

    most_frequent prédit toujours « non » (toutes les catégories sont présentes
    dans moins de 50 % des segments) ; stratified tire au hasard selon la
    fréquence de chaque catégorie. Voir 0_data_preparation/dummy_baseline_evaluation.py.

    Args:
        data: sortie de load_data().
    """
    print("\n[2] Baselines Dummy")
    for strategy in STRATEGIES:
        for split in ("val", "test"):
            row = dummy_baseline_evaluation(data["X_train"], data["Y_train"], data[f"X_{split}"],
                                            data[f"Y_{split}"], strategy, split, verbose=False)
            print(f"    dummy_{strategy:<14} {split:<5} macro-F1 {row['macro_f1']:.3f}")


# =============================================================================
# ÉTAPE 3 — Recherche d'hyperparamètres (GridSearchCV + GroupKFold)
# =============================================================================
def grid_search(spec: ModelSpec, data: dict) -> GridSearchCV:
    """
    Teste toutes les combinaisons de la grille du modèle par validation croisée.

    Pour chaque combinaison :
        1. le train est coupé en 5 folds de politiques (GroupKFold) ;
        2. on entraîne 5 fois sur 4 folds et on mesure la macro-F1 sur le 5e ;
        3. le score de la combinaison est la moyenne des 5 mesures.
    La meilleure combinaison est ensuite réentraînée sur TOUT le train (refit=True).
    La validation et le test ne sont pas utilisés ici.

    Args:
        spec: description du modèle (Pipeline + grille).
        data: sortie de load_data().

    Returns:
        GridSearchCV: recherche terminée ; best_estimator_ est le modèle final.
    """
    n_comb = grid_size(spec)
    print(f"\n[3] {spec.label} : {n_comb} combinaisons x {N_FOLDS} folds = {n_comb * N_FOLDS} entraînements")

    search = GridSearchCV(
        estimator=spec.build(),
        param_grid=spec.param_grid,
        scoring=CV_SCORING,
        cv=GroupKFold(n_splits=N_FOLDS),
        n_jobs=N_JOBS,
        refit=True,
        return_train_score=True,       # permet de repérer le sur-apprentissage (train >> validation)
    )
    start = time.time()
    search.fit(data["X_train"], data["Y_train"], groups=data["groups_train"])
    elapsed = time.time() - start

    # Toutes les combinaisons, triées de la meilleure à la moins bonne
    cv = pd.DataFrame(search.cv_results_)
    cv["params"] = cv["params"].astype(str)
    cv = cv.sort_values("rank_test_score")
    CV_DIR.mkdir(parents=True, exist_ok=True)
    cv.to_csv(CV_DIR / f"{spec.name}.csv", index=False)

    best = cv.iloc[0]
    print(f"    {elapsed:.0f} s | meilleure macro-F1 CV {best['mean_test_score']:.3f} "
          f"(± {best['std_test_score']:.3f}, train {best['mean_train_score']:.3f})")
    print(f"    meilleurs hyperparamètres : {search.best_params_}")
    search.elapsed_ = elapsed
    return search


# =============================================================================
# ÉTAPE 4 — Évaluation du meilleur modèle
# =============================================================================
def evaluate_best(spec: ModelSpec, search: GridSearchCV, data: dict, save_model: bool) -> dict:
    """
    Évalue le modèle retenu par la recherche et sauvegarde ses prédictions.

    Étapes :
        4.1 scores entre 0 et 1 sur la validation et le test ;
        4.2 seuils réglés sur la validation, appliqués au test, lignes dans results.csv ;
        4.3 sauvegarde des scores et des seuils (pour analysis_supervised.py) ;
        4.4 sauvegarde du modèle (modèles linéaires, légers ; Random Forest sur demande).

    Args:
        spec: description du modèle.
        search: recherche terminée (étape 3).
        data: sortie de load_data().
        save_model: sauvegarder aussi le Random Forest (fichier volumineux).

    Returns:
        dict: sortie de evaluate_with_validation() (seuils, lignes val et test).
    """
    model = search.best_estimator_

    # 4.1 Scores
    P_val = predict_scores(spec, model, data["X_val"])
    P_test = predict_scores(spec, model, data["X_test"])

    # 4.2 Évaluation commune (seuils sur val, mesure sur test)
    params = {**search.best_params_, "cv_macro_f1": round(search.best_score_, 4)}
    result = evaluate_with_validation(data["Y_val"], P_val, data["Y_test"], P_test,
                                      model_name=spec.result_name, step=STEP_NAME, params=params,
                                      seed=RANDOM_STATE, verbose=False)
    print(f"    val macro-F1 {result['val']['macro_f1']:.3f} | test macro-F1 {result['test']['macro_f1']:.3f} "
          f"| test micro-F1 {result['test']['micro_f1']:.3f}")

    # 4.3 Prédictions (les identifiants permettent de retrouver le texte de chaque segment)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        PREDICTIONS_DIR / f"{spec.name}.npz",
        P_val=P_val, P_test=P_test, Y_val=data["Y_val"], Y_test=data["Y_test"],
        thresholds=result["thresholds"],
        val_ids=data["val"][["policy", "segment_id"]].to_numpy(dtype=str),
        test_ids=data["test"][["policy", "segment_id"]].to_numpy(dtype=str),
    )

    # 4.4 Modèle entraîné
    if spec.name != "random_forest" or save_model:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODELS_DIR / f"{spec.name}.joblib")
    return result


# =============================================================================
# ÉTAPE 5 — Ablation : effet de class_weight et du réglage des seuils
# =============================================================================
def ablation(spec: ModelSpec, search: GridSearchCV, data: dict) -> list:
    """
    Mesure séparément l'effet de deux réglages, tout le reste étant fixé.

    On garde les meilleurs hyperparamètres de la recherche et on fait varier :
        - class_weight : None  ou  rééquilibré ("balanced")
        - seuils       : 0.5 pour toutes les catégories  ou  réglés sur la validation
    soit 4 variantes. Chaque variante est évaluée sur val et test (lignes
    "1_ablation" dans results.csv). Le gain de chaque réglage se lit en comparant
    deux variantes qui ne diffèrent que par lui.

    Args:
        spec: description du modèle.
        search: recherche terminée (meilleurs hyperparamètres).
        data: sortie de load_data().

    Returns:
        list: une ligne par variante (modèle, class_weight, seuils, macro-F1 val et test).
    """
    rows = []
    best_cw = search.best_params_[spec.class_weight_param]
    for class_weight in (None, spec.balanced_value):
        # Réutilise le modèle de la recherche si class_weight est déjà celui-là
        if class_weight == best_cw:
            model = search.best_estimator_
        else:
            model = spec.build().set_params(**{**search.best_params_, spec.class_weight_param: class_weight})
            model.fit(data["X_train"], data["Y_train"])

        P_val = predict_scores(spec, model, data["X_val"])
        P_test = predict_scores(spec, model, data["X_test"])
        for tune in (False, True):
            result = evaluate_with_validation(
                data["Y_val"], P_val, data["Y_test"], P_test, model_name=spec.result_name,
                step=ABLATION_STEP_NAME, params={**search.best_params_, spec.class_weight_param: class_weight},
                tune=tune, seed=RANDOM_STATE, notes=f"class_weight={class_weight}", verbose=False)
            rows.append({
                "model": spec.name, "label": spec.label,
                "class_weight": str(class_weight), "thresholds": "tuned" if tune else "0.5",
                "val_macro_f1": result["val"]["macro_f1"], "test_macro_f1": result["test"]["macro_f1"],
                "test_micro_f1": result["test"]["micro_f1"],
            })
            print(f"    ablation class_weight={str(class_weight):<18} seuils={'réglés' if tune else '0.5':<7}"
                  f" val {result['val']['macro_f1']:.3f} | test {result['test']['macro_f1']:.3f}")
    return rows


# =============================================================================
# ÉTAPE 6 — Enchaînement et résumé
# =============================================================================
def main(model_names, skip_dummy=False, skip_ablation=False, save_rf_model=False):
    """
    Enchaîne les étapes 1 à 5 pour les modèles demandés, puis écrit un résumé.

    Args:
        model_names: modèles à entraîner (clés de models.MODELS).
        skip_dummy: ne pas relancer les baselines Dummy.
        skip_ablation: ne pas faire l'ablation.
        save_rf_model: sauvegarder aussi le Random Forest entraîné (volumineux).
    """
    data = load_data()                                         # Étape 1
    if not skip_dummy:
        run_dummy_baselines(data)                              # Étape 2

    summary, ablation_rows = {}, []
    for name in model_names:
        spec = MODELS[name]
        search = grid_search(spec, data)                       # Étape 3
        result = evaluate_best(spec, search, data, save_rf_model)   # Étape 4
        if not skip_ablation:
            ablation_rows += ablation(spec, search, data)      # Étape 5

        summary[name] = {
            "label": spec.label,
            "best_params": {k: str(v) for k, v in search.best_params_.items()},
            "cv_macro_f1": search.best_score_,
            "val_macro_f1": result["val"]["macro_f1"],
            "test_macro_f1": result["test"]["macro_f1"],
            "test_micro_f1": result["test"]["micro_f1"],
            "thresholds": [float(t) for t in result["thresholds"]],
            "grid_search_seconds": round(search.elapsed_, 1),
        }

    # --- Écriture des résumés ------------------------------------------------
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
    if ablation_rows:
        pd.DataFrame(ablation_rows).to_csv(OUTPUT_DIR / "ablation.csv", index=False)

    print("\n[6] Résumé (macro-F1)")
    print(pd.DataFrame(summary).T[["cv_macro_f1", "val_macro_f1", "test_macro_f1",
                                   "test_micro_f1"]].astype(float).round(3).to_string())
    best = max(summary, key=lambda m: summary[m]["val_macro_f1"])
    print(f"\nMeilleur modèle sur la VALIDATION : {MODELS[best].label} "
          "(choix fait sur la validation, pas sur le test)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Étape 1 : modèles supervisés TF-IDF (Grp 9).")
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS),
                        help="Modèles à entraîner. Défaut : tous.")
    parser.add_argument("--skip_dummy", action="store_true", help="Ne pas relancer les baselines Dummy.")
    parser.add_argument("--skip_ablation", action="store_true", help="Ne pas faire l'ablation.")
    parser.add_argument("--save_rf_model", action="store_true",
                        help="Sauvegarder aussi le Random Forest entraîné (fichier volumineux).")
    args = parser.parse_args()
    main(args.models, args.skip_dummy, args.skip_ablation, args.save_rf_model)
