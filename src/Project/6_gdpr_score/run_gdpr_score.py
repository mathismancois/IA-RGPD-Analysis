"""
run_gdpr_score.py — Étape 6 : chaque modèle sait-il noter une politique comme les juristes ?
============================================================================================

Question de l'étape
-------------------
Les étapes 1 à 5 mesurent la qualité des modèles segment par segment (macro-F1).
Ici, on les met à l'épreuve sur l'APPLICATION finale : donner une note RGPD sur 100
à une politique entière. Pour chacune des 23 politiques du test, on compare :
    - le score « vrai », calculé à partir des annotations des juristes ;
    - le score prédit par chaque modèle, calculé à partir de ses prédictions.
Le critère est l'écart moyen entre les deux, en points sur 100.

Déroulé
-------
    Étape 1 : segments du test et score « vrai » de chaque politique
    Étape 2 : prédictions de test de chaque modèle disponible (étapes 1, 3, 4, 5)
    Étape 3 : score prédit de chaque politique, pour chaque modèle et chaque seed
    Étape 4 : écart moyen (et sens de l'écart) par modèle
    Étape 5 : écriture des résultats

Prédictions utilisées
---------------------
    - Étapes 1, 3, 4 : probabilités de test + seuils réglés sur la validation (fichiers .npz),
      exactement comme dans l'évaluation commune.
    - Étape 5 : réponses brutes du LLM sur le test (.jsonl), lues avec prompts.parse_response.
    Un modèle dont les fichiers n'existent pas encore est ignoré : relancer le script
    après les runs GPU des étapes 4 et 5 les ajoute automatiquement.

Sorties (results/6_gdpr_score/)
-------------------------------
    gold_scores.csv      score « vrai » et mentions couvertes de chaque politique du test
    policy_scores.csv    score prédit et erreur, pour chaque modèle, seed et politique
    model_ranking.csv    écart moyen par modèle (moyenne ± écart-type sur les seeds), sens de l'écart

Utilisation
-----------
    python run_gdpr_score.py          # quelques secondes, sans GPU

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""

# =============================================================================
# IMPORTS
# =============================================================================
import json

import numpy as np
import pandas as pd

import gdpr_config  # noqa: F401  (doit être importé avant les modules des autres étapes)
from config import SEED
from evaluation import apply_thresholds
from gdpr_config import MIN_SEGMENTS, OUTPUT_DIR, PREDICTION_SOURCES
from gdpr_score import MENTION_NAMES, coverage, score
from train_test_policies_splitting import get_xy, load_split

# Lecture des réponses du LLM : module de l'étape 5 (5_llm_prompting/prompts.py).
# Si l'étape 5 n'est pas encore dans le projet, les modèles LLM sont simplement ignorés.
try:
    from prompts import parse_response
except ModuleNotFoundError:
    parse_response = None


# =============================================================================
# ÉTAPE 1 — Score « vrai » des politiques du test
# =============================================================================
def gold_scores(test: pd.DataFrame, Y_test: np.ndarray) -> pd.DataFrame:
    """
    Score RGPD de chaque politique du test d'après les annotations des juristes.

    Returns:
        pd.DataFrame: une ligne par politique : mentions couvertes (0/1) et score sur 100.
    """
    covered = coverage(Y_test, test["policy"])
    covered["score"] = score(covered)
    return covered


# =============================================================================
# ÉTAPE 2 — Prédictions de test de chaque modèle
# =============================================================================
def _from_npz(path) -> np.ndarray:
    """Prédictions 0/1 d'un fichier .npz : probabilités du test + seuils réglés sur la validation."""
    pred = np.load(path)
    return apply_thresholds(pred["P_test"], pred["thresholds"])


def _from_jsonl(path, n_segments: int):
    """
    Prédictions 0/1 du LLM à partir de ses réponses brutes.
    Renvoie None si le run est incomplet (moins de réponses que de segments du test).
    Une réponse invalide donne « aucune catégorie », comme à l'étape 5.
    """
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["idx"]] = row["response"]
    if len(rows) < n_segments:
        return None
    return np.array([parse_response(rows[i])["vector"] for i in range(n_segments)])


def load_predictions(n_segments: int) -> list:
    """
    Rassemble les prédictions de test de tous les modèles disponibles.

    Noms de fichiers attendus :
        étape 1 : <modèle>.npz                   (un seul run, seed 73)
        étapes 3 et 4 : <modèle>_seed<s>.npz     (un fichier par seed)
        étape 5 : <configuration>_test.jsonl     (un seul run, génération déterministe)

    Args:
        n_segments: nombre de segments du test (contrôle de cohérence).

    Returns:
        list: un dictionnaire par (modèle, seed) : famille, modèle, seed, prédictions (n, 10).
    """
    runs = []
    for family, folder in PREDICTION_SOURCES.items():
        if not folder.exists():
            print(f"    [!] {family} : aucun résultat ({folder} absent), ignoré")
            continue

        if family.startswith("LLM"):
            if parse_response is None:
                print(f"    [!] {family} : dossier 5_llm_prompting/ absent (prompts.py), ignoré")
                continue
            for path in sorted(folder.glob("*_test.jsonl")):
                Y_pred = _from_jsonl(path, n_segments)
                config = path.stem.removesuffix("_test")
                if Y_pred is None:
                    print(f"    [!] LLM {config} : run incomplet, ignoré")
                    continue
                runs.append({"family": family, "model": f"llm_{config}", "seed": SEED, "Y_pred": Y_pred})
            continue

        for path in sorted(folder.glob("*.npz")):
            name, _, seed = path.stem.partition("_seed")
            prefix = {"Classique (étape 1)": "tfidf_", "CNN (étape 3)": "cnn_"}.get(family, "")
            runs.append({"family": family, "model": prefix + name, "seed": int(seed) if seed else SEED,
                         "Y_pred": _from_npz(path)})

    for run in runs:
        if run["Y_pred"].shape[0] != n_segments:
            raise ValueError(f"{run['model']} : {run['Y_pred'].shape[0]} prédictions pour {n_segments} "
                             "segments de test. Les prédictions viennent-elles du même split ?")
    return runs


# =============================================================================
# ÉTAPES 3 et 4 — Score prédit et écart avec le score vrai
# =============================================================================
def score_all(runs: list, test: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    """
    Score prédit de chaque politique pour chaque (modèle, seed), et erreur par rapport au score vrai.

    erreur = score prédit - score vrai
        > 0 : le modèle surnote la politique (il voit des mentions qui n'y sont pas)
        < 0 : il la sous-note (il rate des mentions présentes)

    Returns:
        pd.DataFrame: une ligne par (modèle, seed, politique).
    """
    rows = []
    for run in runs:
        predicted = score(coverage(run["Y_pred"], test["policy"]))
        for policy, value in predicted.items():
            rows.append({"family": run["family"], "model": run["model"], "seed": run["seed"],
                         "policy": policy, "gold_score": gold.loc[policy, "score"],
                         "pred_score": value, "error": value - gold.loc[policy, "score"]})
    return pd.DataFrame(rows)


def constant_reference(train: pd.DataFrame, Y_train: np.ndarray, gold: pd.DataFrame) -> pd.DataFrame:
    """
    Référence pour lire les écarts : donner à TOUTES les politiques du test la même note,
    la moyenne des scores vrais des politiques du TRAIN (sans regarder le texte).
    Un modèle utile doit avoir un écart moyen nettement plus petit que cette référence.

    Returns:
        pd.DataFrame: mêmes colonnes que score_all(), famille « Référence ».
    """
    constant = gold_scores(train, Y_train)["score"].mean()
    return pd.DataFrame({"family": "Référence", "model": "score_constant", "seed": SEED,
                         "policy": gold.index, "gold_score": gold["score"].to_numpy(),
                         "pred_score": constant, "error": constant - gold["score"].to_numpy()})


def rank_models(policy_scores: pd.DataFrame) -> pd.DataFrame:
    """
    Écart moyen par modèle.

    4.1 Pour chaque (modèle, seed) : écart moyen absolu |erreur| sur les 23 politiques (MAE),
        et erreur moyenne signée (biais : surnote si > 0, sous-note si < 0).
    4.2 Pour chaque modèle : moyenne et écart-type de ces valeurs sur les seeds.

    Returns:
        pd.DataFrame: une ligne par modèle, triée du plus fidèle (plus petit écart) au moins fidèle.
    """
    per_seed = policy_scores.groupby(["family", "model", "seed"]).agg(          # 4.1
        mae=("error", lambda e: e.abs().mean()), bias=("error", "mean")).reset_index()
    ranking = per_seed.groupby(["family", "model"]).agg(                        # 4.2
        mae_mean=("mae", "mean"), mae_std=("mae", "std"), bias_mean=("bias", "mean"),
        n_seeds=("seed", "count")).reset_index()
    return ranking.sort_values("mae_mean").reset_index(drop=True)


# =============================================================================
# ÉTAPE 5 — Enchaînement et écriture des résultats
# =============================================================================
def main():
    """Calcule le score vrai, les scores prédits de chaque modèle et leur écart moyen."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Étape 1 : test et score vrai (le train ne sert qu'à la référence « score constant »)
    train, _, test = load_split()
    _, Y_test = get_xy(test)
    gold = gold_scores(test, Y_test)
    gold.to_csv(OUTPUT_DIR / "gold_scores.csv")
    print(f"[1] {len(gold)} politiques de test | score vrai : moyenne {gold['score'].mean():.1f}, "
          f"de {gold['score'].min():.1f} à {gold['score'].max():.1f} (règle : au moins {MIN_SEGMENTS} segment)")

    # Étape 2 : prédictions disponibles
    runs = load_predictions(len(test))
    print(f"[2] {len(runs)} run(s) trouvé(s) : {sorted({r['model'] for r in runs})}")

    # Étapes 3 et 4 : scores prédits et écarts
    policy_scores = score_all(runs, test, gold)
    policy_scores = pd.concat([policy_scores, constant_reference(train, get_xy(train)[1], gold)],
                              ignore_index=True)
    policy_scores.to_csv(OUTPUT_DIR / "policy_scores.csv", index=False)
    ranking = rank_models(policy_scores)
    ranking.to_csv(OUTPUT_DIR / "model_ranking.csv", index=False)

    print("\n[4] Écart moyen entre score prédit et score vrai (points sur 100, plus petit = mieux)")
    for _, r in ranking.iterrows():
        std = "" if np.isnan(r["mae_std"]) else f" ± {r['mae_std']:.1f}"
        sens = "surnote" if r["bias_mean"] > 0.5 else ("sous-note" if r["bias_mean"] < -0.5 else "sans biais net")
        print(f"    {r['model']:<22} {r['mae_mean']:5.1f}{std:<7} ({sens}, {r['bias_mean']:+.1f})")
    print(f"\nMentions notées : {', '.join(MENTION_NAMES)}")


if __name__ == "__main__":
    main()
