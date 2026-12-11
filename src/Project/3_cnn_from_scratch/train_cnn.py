"""
train_cnn.py — Étape 3 : entraînement du CNN texte (from scratch, PyTorch)
===========================================================================

Question de l'étape
-------------------
Un réseau qui lit les mots DANS L'ORDRE (groupes de 3 à 5 mots) fait-il mieux
que le TF-IDF de l'étape 1 ? Et des embeddings pré-entraînés (GloVe) aident-ils
un modèle entraîné sur seulement 2 529 segments ?

Déroulé
-------
    Étape 1 : matériel (GPU / CPU) et reproductibilité (seeds)
    Étape 2 : données : vocabulaire du train, encodage, pos_weight, GloVe
    Étape 3 : entraînement d'un modèle : boucle par epoch + early stopping
    Étape 4 : grille d'hyperparamètres, notée sur la validation (seed 73)
    Étape 5 : meilleure configuration de chaque variante relancée avec 3 seeds,
              évaluation commune (seuils sur val, mesure sur test) -> results.csv
    Étape 6 : résumé (moyenne ± écart-type sur les seeds)

Règles respectées
-----------------
    - Vocabulaire, poids des catégories et paramètres appris sur le TRAIN uniquement.
    - Early stopping et choix des hyperparamètres sur la VALIDATION (macro-F1 au seuil 0.5).
    - Le test n'est utilisé qu'à l'étape 5, une fois tous les choix faits.
    - 3 seeds : un réseau dépend de son initialisation aléatoire ; la moyenne et
      l'écart-type disent si une différence entre variantes est réelle ou due au hasard.

Sorties (results/3_cnn/)
------------------------
    grid_results.csv          toutes les configurations testées et leur macro-F1 de validation
    training_curves.csv       perte et macro-F1 par epoch, pour chaque run final
    predictions/<v>_seed<s>.npz   probabilités val/test et seuils de chaque run final
    models/cnn_<variante>.pt  poids du modèle (seed 73) + vocabulaire, pour l'analyse
    cnn_summary.csv           moyenne ± écart-type par variante
    results/results.csv       lignes "3_cnn" (une par variante, seed et ensemble)

Utilisation
-----------
    python train_cnn.py                         # tout (GPU : quelques minutes)
    python train_cnn.py --variants random       # seulement les embeddings aléatoires
    python train_cnn.py --quick                 # test rapide du code (1 config, 2 epochs, 1 seed)

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""

# =============================================================================
# IMPORTS
# =============================================================================
import argparse
import itertools
import json
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

import cnn_config  # noqa: F401  (doit être importé avant les modules de l'étape 0)
from cnn_config import (BATCH_SIZE, DEVICE, EMBEDDING_DIM, EMBEDDING_VARIANTS, FILTER_SIZES, GLOVE_PATH,
                        MAX_EPOCHS, MAX_LEN, MIN_FREQ, OUTPUT_DIR, PARAM_GRID, PATIENCE, POS_WEIGHT, SEEDS,
                        STEP_NAME, WEIGHT_DECAY)
from cnn_model import TextCNN, count_parameters
from evaluation import evaluate_with_validation
from text_data import Vocabulary, compute_pos_weight, encode_texts, load_glove, make_loader, unknown_rate
from train_test_policies_splitting import get_xy, load_split


# =============================================================================
# ÉTAPE 1 — Matériel et reproductibilité
# =============================================================================
def get_device() -> torch.device:
    """GPU NVIDIA (CUDA) s'il est disponible et DEVICE vaut "auto", sinon CPU."""
    if DEVICE == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(DEVICE)


def set_seed(seed: int):
    """
    Fixe toutes les sources de hasard (Python, NumPy, PyTorch CPU et GPU).

    cudnn.deterministic=True force des convolutions GPU déterministes : même
    seed -> mêmes poids -> mêmes résultats, au prix d'un entraînement un peu plus lent.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =============================================================================
# ÉTAPE 2 — Données
# =============================================================================
def prepare_data() -> dict:
    """
    Charge le split, construit le vocabulaire du train et encode les trois ensembles.

    Returns:
        dict: vocabulaire, identifiants (ids_*) et étiquettes (Y_*) de chaque ensemble,
        pos_weight, matrice GloVe (ou None si le fichier est absent) et sa couverture.
    """
    train, val, test = load_split()
    d = {"train": train, "val": val, "test": test}
    for name, df in d.copy().items():
        d[f"X_{name}"], d[f"Y_{name}"] = get_xy(df)

    # Vocabulaire : TRAIN uniquement
    d["vocab"] = Vocabulary(d["X_train"], MIN_FREQ)
    for name in ("train", "val", "test"):
        d[f"ids_{name}"] = encode_texts(list(d[f"X_{name}"]), d["vocab"], MAX_LEN)
    d["pos_weight"] = compute_pos_weight(d["Y_train"]) if POS_WEIGHT else None
    print(f"[2] Vocabulaire : {len(d['vocab'])} mots (min_freq={MIN_FREQ}) | "
          f"mots inconnus : val {unknown_rate(d['ids_val']):.1%}, test {unknown_rate(d['ids_test']):.1%}")

    # GloVe, si le fichier a été téléchargé
    d["glove"], d["glove_coverage"] = None, None
    if GLOVE_PATH.exists():
        d["glove"], d["glove_coverage"] = load_glove(GLOVE_PATH, d["vocab"], EMBEDDING_DIM)
        print(f"    GloVe : {d['glove_coverage']:.1%} du vocabulaire trouvé dans {GLOVE_PATH.name}")
    else:
        print(f"[!] GloVe absent ({GLOVE_PATH}) : variantes glove_* ignorées. "
              "Voir cnn_config.py pour le téléchargement.")
    return d


def build_model(variant: str, config: dict, d: dict) -> TextCNN:
    """
    Crée un TextCNN pour une variante d'embeddings et une configuration.

    Args:
        variant: "random", "glove_finetune" ou "glove_frozen".
        config: hyperparamètres (dropout, n_filters ; lr est utilisé par l'optimiseur).
        d: sortie de prepare_data().

    Returns:
        TextCNN: modèle non entraîné.
    """
    pretrained = d["glove"] if variant.startswith("glove") else None
    return TextCNN(vocab_size=len(d["vocab"]), embedding_dim=EMBEDDING_DIM, n_filters=config["n_filters"],
                   dropout=config["dropout"], filter_sizes=FILTER_SIZES, pretrained=pretrained,
                   freeze=(variant == "glove_frozen"))


# =============================================================================
# ÉTAPE 3 — Entraînement d'un modèle
# =============================================================================
@torch.no_grad()
def predict_proba(model: TextCNN, ids: torch.Tensor, device, batch_size: int = 256) -> np.ndarray:
    """
    Probabilités par catégorie, forme (n, 10).

    model.eval() désactive le dropout (prédiction déterministe) ;
    torch.no_grad() évite de calculer les gradients (plus rapide, moins de mémoire).
    """
    model.eval()
    out = [torch.sigmoid(model(ids[i:i + batch_size].to(device))).cpu() for i in range(0, len(ids), batch_size)]
    return torch.cat(out).numpy()


def macro_f1_05(Y, P) -> float:
    """Macro-F1 au seuil 0.5 : critère d'early stopping et de choix des hyperparamètres."""
    return f1_score(Y, (P >= 0.5).astype(int), average="macro", zero_division=0)


def fit(variant: str, config: dict, seed: int, d: dict, device, max_epochs: int = MAX_EPOCHS) -> dict:
    """
    Entraîne un CNN avec early stopping sur la validation.

    Pour chaque epoch :
        1. passage sur tout le train par lots : prédiction -> perte -> rétropropagation
           -> mise à jour des poids (Adam) ;
        2. mesure de la perte et de la macro-F1 (seuil 0.5) sur la validation ;
        3. si la macro-F1 de validation est la meilleure jusqu'ici, on garde une copie
           des poids ; sinon on compte une epoch sans progrès.
    Arrêt après PATIENCE epochs sans progrès, puis retour aux meilleurs poids.

    Args:
        variant: variante d'embeddings.
        config: lr, dropout, n_filters.
        seed: graine (initialisation des poids et ordre des lots).
        d: sortie de prepare_data().
        device: GPU ou CPU.
        max_epochs: nombre maximal d'epochs.

    Returns:
        dict: modèle aux meilleurs poids, historique par epoch, meilleure epoch,
        meilleure macro-F1 de validation, durée.
    """
    set_seed(seed)
    model = build_model(variant, config, d).to(device)
    pos_weight = d["pos_weight"].to(device) if d["pos_weight"] is not None else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)       # sigmoïde + entropie croisée, par catégorie
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                 lr=config["lr"], weight_decay=WEIGHT_DECAY)
    train_loader = make_loader(d["ids_train"], d["Y_train"], BATCH_SIZE, shuffle=True, seed=seed)
    Y_val_t = torch.as_tensor(np.asarray(d["Y_val"]), dtype=torch.float32)

    history, best = [], {"f1": -1.0, "epoch": 0, "state": None}
    start, waited = time.time(), 0
    for epoch in range(1, max_epochs + 1):
        # --- 1. Une epoch d'entraînement --------------------------------------------
        model.train()                                   # active le dropout
        total = 0.0
        for ids, Y in train_loader:
            ids, Y = ids.to(device), Y.to(device)
            optimizer.zero_grad()                       # remet les gradients à zéro
            loss = criterion(model(ids), Y)             # prédiction + perte
            loss.backward()                             # rétropropagation
            optimizer.step()                            # mise à jour des poids
            total += loss.item() * len(ids)
        train_loss = total / len(d["ids_train"])

        # --- 2. Mesure sur la validation -------------------------------------------
        P_val = predict_proba(model, d["ids_val"], device)
        val_loss = criterion(torch.logit(torch.as_tensor(P_val).clamp(1e-6, 1 - 1e-6)).to(device),
                             Y_val_t.to(device)).item()
        val_f1 = macro_f1_05(d["Y_val"], P_val)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_macro_f1": val_f1})

        # --- 3. Early stopping -------------------------------------------------------
        if val_f1 > best["f1"]:
            best = {"f1": val_f1, "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            waited = 0
        else:
            waited += 1
            if waited >= PATIENCE:
                break

    model.load_state_dict(best["state"])                # retour aux meilleurs poids
    return {"model": model, "history": history, "best_epoch": best["epoch"], "best_val_f1": best["f1"],
            "epochs_run": len(history), "seconds": time.time() - start}


# =============================================================================
# ÉTAPE 4 — Grille d'hyperparamètres (validation, seed 73)
# =============================================================================
def grid_configs(quick: bool) -> list:
    """Toutes les combinaisons de PARAM_GRID (une seule en mode --quick)."""
    keys = list(PARAM_GRID)
    configs = [dict(zip(keys, values)) for values in itertools.product(*(PARAM_GRID[k] for k in keys))]
    return configs[:1] if quick else configs


def grid_search(variants: list, d: dict, device, quick: bool, max_epochs: int) -> pd.DataFrame:
    """
    Entraîne chaque configuration de la grille pour chaque variante, avec la première seed,
    et note la meilleure macro-F1 de validation atteinte (avec early stopping).

    Returns:
        pd.DataFrame: une ligne par (variante, configuration), triée par variante puis score.
    """
    configs = grid_configs(quick)
    print(f"\n[4] Grille : {len(variants)} variante(s) x {len(configs)} configurations (seed {SEEDS[0]})")
    rows = []
    for variant in variants:
        for config in configs:
            run = fit(variant, config, SEEDS[0], d, device, max_epochs)
            params = count_parameters(run["model"])
            rows.append({"variant": variant, **config, "best_val_macro_f1": run["best_val_f1"],
                         "best_epoch": run["best_epoch"], "epochs_run": run["epochs_run"],
                         "seconds": round(run["seconds"], 1), "trainable_params": params["trainable"]})
            print(f"    {variant:<15} lr={config['lr']:<7} dropout={config['dropout']} "
                  f"filters={config['n_filters']:<4} -> val macro-F1 {run['best_val_f1']:.3f} "
                  f"(epoch {run['best_epoch']}/{run['epochs_run']}, {run['seconds']:.0f} s)")
    grid = pd.DataFrame(rows).sort_values(["variant", "best_val_macro_f1"], ascending=[True, False])
    grid.to_csv(OUTPUT_DIR / "grid_results.csv", index=False)
    return grid


# =============================================================================
# ÉTAPE 5 — Runs finaux : 3 seeds par variante, évaluation commune
# =============================================================================
def final_runs(grid: pd.DataFrame, d: dict, device, seeds: list, max_epochs: int) -> pd.DataFrame:
    """
    Relance la meilleure configuration de chaque variante avec chaque seed.

    Pour chaque run : seuils réglés sur la validation, mesure sur le test
    (evaluate_with_validation), prédictions et courbes sauvegardées.
    Le modèle de la première seed est sauvegardé pour l'analyse.

    Returns:
        pd.DataFrame: une ligne par (variante, seed) avec macro/micro-F1 val et test.
    """
    (OUTPUT_DIR / "predictions").mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "models").mkdir(parents=True, exist_ok=True)
    rows, curves = [], []
    print(f"\n[5] Runs finaux : meilleure configuration x seeds {seeds}")
    for variant, part in grid.groupby("variant", sort=False):
        best = part.iloc[0]
        config = {"lr": float(best["lr"]), "dropout": float(best["dropout"]), "n_filters": int(best["n_filters"])}
        for seed in seeds:
            run = fit(variant, config, seed, d, device, max_epochs)
            P_val = predict_proba(run["model"], d["ids_val"], device)
            P_test = predict_proba(run["model"], d["ids_test"], device)
            params = {**config, "variant": variant, "best_epoch": run["best_epoch"], "max_len": MAX_LEN,
                      "filter_sizes": list(FILTER_SIZES), "batch_size": BATCH_SIZE, "pos_weight": POS_WEIGHT}
            result = evaluate_with_validation(d["Y_val"], P_val, d["Y_test"], P_test, model_name=f"cnn_{variant}",
                                              step=STEP_NAME, params=params, seed=seed,
                                              notes=f"seed={seed}", verbose=False)
            rows.append({"variant": variant, "seed": seed, **config, "best_epoch": run["best_epoch"],
                         "val_macro_f1": result["val"]["macro_f1"], "test_macro_f1": result["test"]["macro_f1"],
                         "test_micro_f1": result["test"]["micro_f1"], "seconds": round(run["seconds"], 1)})
            curves += [{"variant": variant, "seed": seed, **h} for h in run["history"]]
            print(f"    cnn_{variant:<15} seed {seed} : val {rows[-1]['val_macro_f1']:.3f} | "
                  f"test {rows[-1]['test_macro_f1']:.3f} (epoch {run['best_epoch']})")

            np.savez_compressed(OUTPUT_DIR / "predictions" / f"{variant}_seed{seed}.npz",
                                P_val=P_val, P_test=P_test, Y_val=d["Y_val"], Y_test=d["Y_test"],
                                thresholds=result["thresholds"])
            if seed == seeds[0]:
                torch.save({"state_dict": run["model"].state_dict(), "config": config, "variant": variant,
                            "vocab": d["vocab"].itos, "embedding_dim": EMBEDDING_DIM,
                            "filter_sizes": list(FILTER_SIZES), "max_len": MAX_LEN},
                           OUTPUT_DIR / "models" / f"cnn_{variant}.pt")

    pd.DataFrame(curves).to_csv(OUTPUT_DIR / "training_curves.csv", index=False)
    runs = pd.DataFrame(rows)
    runs.to_csv(OUTPUT_DIR / "final_runs.csv", index=False)
    return runs


# =============================================================================
# ÉTAPE 6 — Enchaînement et résumé
# =============================================================================
def main(variants=None, quick=False):
    """
    Enchaîne les étapes 1 à 5 et écrit le résumé par variante.

    Args:
        variants: variantes d'embeddings à entraîner (défaut : toutes celles possibles).
        quick: test rapide du code (1 configuration, 2 epochs, 1 seed).
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()                                                        # Étape 1
    name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[1] Matériel : {name}")

    d = prepare_data()                                                           # Étape 2
    variants = variants or EMBEDDING_VARIANTS
    if d["glove"] is None:
        variants = [v for v in variants if not v.startswith("glove")]
    max_epochs = 2 if quick else MAX_EPOCHS
    seeds = SEEDS[:1] if quick else SEEDS

    grid = grid_search(variants, d, device, quick, max_epochs)                  # Étape 4
    runs = final_runs(grid, d, device, seeds, max_epochs)                       # Étape 5

    summary = runs.groupby("variant").agg(
        val_macro_f1_mean=("val_macro_f1", "mean"), val_macro_f1_std=("val_macro_f1", "std"),
        test_macro_f1_mean=("test_macro_f1", "mean"), test_macro_f1_std=("test_macro_f1", "std"),
        test_micro_f1_mean=("test_micro_f1", "mean"), n_seeds=("seed", "count"))
    summary["glove_coverage"] = d["glove_coverage"]
    summary.to_csv(OUTPUT_DIR / "cnn_summary.csv")
    (OUTPUT_DIR / "data_info.json").write_text(json.dumps({
        "device": name, "vocab_size": len(d["vocab"]), "unknown_rate_test": unknown_rate(d["ids_test"]),
        "glove_coverage": d["glove_coverage"], "quick": quick}, indent=2), encoding="utf-8")

    print("\n[6] Résumé (macro-F1, moyenne ± écart-type sur les seeds)")
    for variant, r in summary.iterrows():
        std = 0.0 if np.isnan(r["test_macro_f1_std"]) else r["test_macro_f1_std"]
        print(f"    cnn_{variant:<15} val {r['val_macro_f1_mean']:.3f} | test {r['test_macro_f1_mean']:.3f} ± {std:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Étape 3 : CNN texte from scratch (Grp 9).")
    parser.add_argument("--variants", nargs="+", choices=EMBEDDING_VARIANTS, default=None,
                        help="Variantes d'embeddings à entraîner. Défaut : toutes (GloVe si le fichier existe).")
    parser.add_argument("--quick", action="store_true",
                        help="Test rapide du code : 1 configuration, 2 epochs, 1 seed (résultats non significatifs).")
    args = parser.parse_args()
    main(args.variants, args.quick)
