"""
train_bert.py — Étape 4 : fine-tuning de BERT et PrivBERT
==========================================================

Question de l'étape
-------------------
Un modèle pré-entraîné sur des milliards de mots (BERT) fait-il mieux que le
TF-IDF et le CNN des étapes précédentes ? Et un modèle pré-entraîné sur des
politiques de confidentialité (PrivBERT) fait-il mieux qu'un modèle généraliste ?

Le fine-tuning en une phrase
----------------------------
On part d'un modèle qui « connaît » déjà la langue, on ajoute une couche de
sortie à 10 neurones (une par catégorie), et on ré-entraîne le tout quelques
epochs, avec un petit learning rate, sur nos 2 529 segments.

Déroulé
-------
    Étape 1 : matériel (GPU / précision mixte) et reproductibilité
    Étape 2 : données : tokenisation avec le tokenizer de chaque modèle
    Étape 3 : entraînement d'un modèle : AdamW + warmup linéaire + fp16 + early stopping
    Étape 4 : grille de learning rate, notée sur la validation (seed 73)
    Étape 5 : meilleur learning rate de chaque modèle relancé avec 3 seeds,
              évaluation commune (seuils sur val, mesure sur test) -> results.csv
    Étape 6 : résumé (moyenne ± écart-type sur les seeds)

Règles respectées
-----------------
    - Mêmes données, même split, même perte pondérée (pos_weight) qu'à l'étape 3.
    - Early stopping et choix du learning rate sur la VALIDATION (macro-F1 au seuil 0.5).
    - Le test n'est utilisé qu'à l'étape 5.

Sorties (results/4_transformers/)
---------------------------------
    grid_results.csv, final_runs.csv, training_curves.csv, transformers_summary.csv
    predictions/<modèle>_seed<s>.npz    probabilités val/test et seuils
    models/<modèle>/                    modèle fine-tuné (seed 73), seulement avec --save_models
    data_info.json                      matériel, longueur des segments en jetons par tokenizer
    results/results.csv                 lignes "4_transformers"

Utilisation
-----------
    python train_bert.py                          # BERT et PrivBERT (GPU 8-12 Go : ~30 à 60 min)
    python train_bert.py --models privbert        # un seul modèle
    python train_bert.py --save_models            # garde aussi les modèles fine-tunés (~440 Mo chacun)
    python train_bert.py --model legalbert=nlpaueb/legal-bert-base-uncased   # ajouter / remplacer un modèle
    python train_bert.py --quick                  # test du code : 1 learning rate, 1 epoch, 1 seed

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""

# =============================================================================
# IMPORTS
# =============================================================================
import argparse
import json
import math
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

import bert_config  # noqa: F401  (doit être importé avant les modules de l'étape 0)
from bert_config import (BATCH_SIZE, DEVICE, FP16, GRAD_ACCUMULATION, LR_GRID, MAX_EPOCHS, MAX_GRAD_NORM,
                         MAX_LEN, MODELS, OUTPUT_DIR, PATIENCE, POS_WEIGHT, SEEDS, STEP_NAME, WARMUP_RATIO,
                         WEIGHT_DECAY)
from bert_data import compute_pos_weight, load_tokenizer, make_loader, tokenize
from config import CATEGORIES
from evaluation import evaluate_with_validation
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
    """Fixe toutes les sources de hasard (Python, NumPy, PyTorch CPU et GPU)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =============================================================================
# ÉTAPE 2 — Données
# =============================================================================
def load_data() -> dict:
    """Recharge le split de l'étape 0 : textes et matrices multi-label des trois ensembles."""
    train, val, test = load_split()
    d = {}
    for name, df in (("train", train), ("val", val), ("test", test)):
        d[f"X_{name}"], d[f"Y_{name}"] = get_xy(df)
    d["pos_weight"] = compute_pos_weight(d["Y_train"]) if POS_WEIGHT else None
    return d


def prepare_model_inputs(name: str, model_id: str, d: dict) -> dict:
    """
    Tokenise les trois ensembles avec le tokenizer du modèle.

    Returns:
        dict: tokenizer, identifiants de jetons par ensemble, statistiques de longueur.
    """
    tokenizer = load_tokenizer(name, model_id)
    inputs = {"tokenizer": tokenizer}
    for split in ("train", "val", "test"):
        enc = tokenize(tokenizer, d[f"X_{split}"], MAX_LEN)
        inputs[f"ids_{split}"] = enc["input_ids"]
        if split == "train":
            inputs["stats"] = {"mean_tokens_train": enc["mean_tokens"], "truncated_share_train": enc["truncated_share"]}
    print(f"    {name} : {inputs['stats']['mean_tokens_train']:.0f} jetons par segment en moyenne, "
          f"{inputs['stats']['truncated_share_train']:.1%} tronqués à {MAX_LEN}")
    return inputs


# =============================================================================
# ÉTAPE 3 — Entraînement d'un modèle
# =============================================================================
@torch.no_grad()
def predict_proba(model, input_ids: list, tokenizer, device, use_amp: bool) -> np.ndarray:
    """
    Probabilités par catégorie, forme (n, 10). model.eval() désactive le dropout.
    """
    model.eval()
    loader = make_loader(input_ids, np.zeros((len(input_ids), len(CATEGORIES))), tokenizer,
                         batch_size=64, shuffle=False)
    out = []
    for batch, _ in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(**batch).logits
        out.append(torch.sigmoid(logits.float()).cpu())
    return torch.cat(out).numpy()


def build_optimizer(model, lr: float):
    """
    AdamW avec weight decay, sauf sur les biais et les LayerNorm (pratique standard pour BERT :
    régulariser ces paramètres n'apporte rien et peut gêner l'apprentissage).
    """
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
         "weight_decay": WEIGHT_DECAY},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
         "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr)


def fit(name: str, model_id: str, lr: float, seed: int, d: dict, inputs: dict, device,
        max_epochs: int = MAX_EPOCHS) -> dict:
    """
    Fine-tune un modèle avec early stopping sur la validation.

    Pour chaque epoch :
        1. passage sur le train par lots, en précision mixte (fp16) sur GPU :
           prédiction -> perte pondérée -> rétropropagation -> écrêtage des gradients
           -> mise à jour (AdamW) -> nouveau learning rate (planning linéaire) ;
        2. macro-F1 et perte sur la validation ;
        3. on garde les poids de la meilleure epoch ; arrêt après PATIENCE epochs sans progrès.

    Planning du learning rate (« warmup linéaire ») : il monte de 0 à lr pendant
    les WARMUP_RATIO premiers pas, puis redescend linéairement vers 0. Démarrer
    doucement évite d'abîmer d'emblée les connaissances du modèle pré-entraîné.

    Args:
        name: nom court du modèle.
        model_id: identifiant HuggingFace ou dossier local.
        lr: learning rate maximal.
        seed: graine (initialisation de la couche de sortie, dropout, ordre des lots).
        d: sortie de load_data().
        inputs: sortie de prepare_model_inputs().
        device: GPU ou CPU.
        max_epochs: nombre maximal d'epochs.

    Returns:
        dict: modèle aux meilleurs poids, historique, meilleure epoch, meilleure macro-F1, durée.
    """
    set_seed(seed)
    use_amp = FP16 and device.type == "cuda"
    # Le modèle pré-entraîné + une couche de sortie à 10 neurones, initialisée au hasard (selon la seed).
    # ignore_mismatched_sizes=True : si le modèle a déjà une tête de classification d'une autre taille,
    # elle est remplacée par une neuve au lieu de provoquer une erreur.
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, num_labels=len(CATEGORIES), problem_type="multi_label_classification",
        ignore_mismatched_sizes=True).to(device)

    pos_weight = d["pos_weight"].to(device) if d["pos_weight"] is not None else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    train_loader = make_loader(inputs["ids_train"], d["Y_train"], inputs["tokenizer"], BATCH_SIZE,
                               shuffle=True, seed=seed)
    optimizer = build_optimizer(model, lr)
    steps_per_epoch = math.ceil(len(train_loader) / GRAD_ACCUMULATION)
    total_steps = steps_per_epoch * max_epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(WARMUP_RATIO * total_steps), total_steps)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)   # évite que de petits gradients fp16 deviennent 0

    history, best, waited, start = [], {"f1": -1.0, "epoch": 0, "state": None}, 0, time.time()
    for epoch in range(1, max_epochs + 1):
        # --- 1. Une epoch d'entraînement --------------------------------------------
        model.train()
        total, optimizer_step = 0.0, 0
        for step, (batch, Y) in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            Y = Y.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**batch).logits
            loss = criterion(logits.float(), Y) / GRAD_ACCUMULATION
            scaler.scale(loss).backward()
            total += loss.item() * GRAD_ACCUMULATION * len(Y)
            if step % GRAD_ACCUMULATION == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                optimizer_step += 1
        train_loss = total / len(inputs["ids_train"])

        # --- 2. Validation -----------------------------------------------------------
        P_val = predict_proba(model, inputs["ids_val"], inputs["tokenizer"], device, use_amp)
        P_t = torch.as_tensor(P_val).clamp(1e-6, 1 - 1e-6)
        val_loss = nn.BCEWithLogitsLoss(pos_weight=d["pos_weight"])(
            torch.logit(P_t), torch.as_tensor(np.asarray(d["Y_val"]), dtype=torch.float32)).item()
        val_f1 = f1_score(d["Y_val"], (P_val >= 0.5).astype(int), average="macro", zero_division=0)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_macro_f1": val_f1,
                        "lr_end": scheduler.get_last_lr()[0]})

        # --- 3. Early stopping ----------------------------------------------------------
        if val_f1 > best["f1"]:
            best = {"f1": val_f1, "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            waited = 0
        else:
            waited += 1
            if waited >= PATIENCE:
                break

    model.load_state_dict(best["state"])
    return {"model": model, "history": history, "best_epoch": best["epoch"], "best_val_f1": best["f1"],
            "epochs_run": len(history), "seconds": time.time() - start, "use_amp": use_amp}


def release(model):
    """Libère la mémoire GPU d'un modèle dont on n'a plus besoin."""
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# =============================================================================
# ÉTAPE 4 — Grille de learning rate (validation, seed 73)
# =============================================================================
def grid_search(models: dict, d: dict, all_inputs: dict, device, lrs: list, max_epochs: int) -> pd.DataFrame:
    """
    Fine-tune chaque modèle avec chaque learning rate de la grille (première seed) et
    note la meilleure macro-F1 de validation.

    Returns:
        pd.DataFrame: une ligne par (modèle, learning rate), triée par score décroissant.
    """
    print(f"\n[4] Grille : {len(models)} modèle(s) x learning rates {lrs} (seed {SEEDS[0]})")
    rows = []
    for name, model_id in models.items():
        for lr in lrs:
            run = fit(name, model_id, lr, SEEDS[0], d, all_inputs[name], device, max_epochs)
            n_params = sum(p.numel() for p in run["model"].parameters())
            rows.append({"model": name, "model_id": model_id, "lr": lr, "best_val_macro_f1": run["best_val_f1"],
                         "best_epoch": run["best_epoch"], "epochs_run": run["epochs_run"],
                         "seconds": round(run["seconds"], 1), "parameters": n_params})
            print(f"    {name:<10} lr={lr:<8g} -> val macro-F1 {run['best_val_f1']:.3f} "
                  f"(epoch {run['best_epoch']}/{run['epochs_run']}, {run['seconds']:.0f} s)")
            release(run["model"])
    grid = pd.DataFrame(rows).sort_values(["model", "best_val_macro_f1"], ascending=[True, False])
    grid.to_csv(OUTPUT_DIR / "grid_results.csv", index=False)
    return grid


# =============================================================================
# ÉTAPE 5 — Runs finaux : 3 seeds par modèle, évaluation commune
# =============================================================================
def final_runs(grid: pd.DataFrame, d: dict, all_inputs: dict, device, seeds: list, max_epochs: int,
               save_models: bool) -> pd.DataFrame:
    """
    Relance le meilleur learning rate de chaque modèle avec chaque seed, puis
    seuils réglés sur la validation et mesure sur le test (evaluate_with_validation).

    Returns:
        pd.DataFrame: une ligne par (modèle, seed).
    """
    (OUTPUT_DIR / "predictions").mkdir(parents=True, exist_ok=True)
    rows, curves = [], []
    print(f"\n[5] Runs finaux : meilleur learning rate x seeds {seeds}")
    for name, part in grid.groupby("model", sort=False):
        best = part.iloc[0]
        lr, model_id = float(best["lr"]), best["model_id"]
        inputs = all_inputs[name]
        for seed in seeds:
            run = fit(name, model_id, lr, seed, d, inputs, device, max_epochs)
            P_val = predict_proba(run["model"], inputs["ids_val"], inputs["tokenizer"], device, run["use_amp"])
            P_test = predict_proba(run["model"], inputs["ids_test"], inputs["tokenizer"], device, run["use_amp"])
            params = {"model_id": model_id, "lr": lr, "best_epoch": run["best_epoch"], "max_len": MAX_LEN,
                      "batch_size": BATCH_SIZE * GRAD_ACCUMULATION, "warmup_ratio": WARMUP_RATIO,
                      "weight_decay": WEIGHT_DECAY, "pos_weight": POS_WEIGHT, "fp16": run["use_amp"]}
            result = evaluate_with_validation(d["Y_val"], P_val, d["Y_test"], P_test, model_name=name,
                                              step=STEP_NAME, params=params, seed=seed,
                                              notes=f"seed={seed}", verbose=False)
            rows.append({"model": name, "seed": seed, "lr": lr, "best_epoch": run["best_epoch"],
                         "val_macro_f1": result["val"]["macro_f1"], "test_macro_f1": result["test"]["macro_f1"],
                         "test_micro_f1": result["test"]["micro_f1"], "seconds": round(run["seconds"], 1)})
            curves += [{"model": name, "seed": seed, **h} for h in run["history"]]
            print(f"    {name:<10} seed {seed} : val {rows[-1]['val_macro_f1']:.3f} | "
                  f"test {rows[-1]['test_macro_f1']:.3f} (epoch {run['best_epoch']}, {run['seconds']:.0f} s)")

            np.savez_compressed(OUTPUT_DIR / "predictions" / f"{name}_seed{seed}.npz",
                                P_val=P_val, P_test=P_test, Y_val=d["Y_val"], Y_test=d["Y_test"],
                                thresholds=result["thresholds"])
            if save_models and seed == seeds[0]:
                out = OUTPUT_DIR / "models" / name
                run["model"].save_pretrained(out)
                inputs["tokenizer"].save_pretrained(out)
            release(run["model"])

    pd.DataFrame(curves).to_csv(OUTPUT_DIR / "training_curves.csv", index=False)
    runs = pd.DataFrame(rows)
    runs.to_csv(OUTPUT_DIR / "final_runs.csv", index=False)
    return runs


# =============================================================================
# ÉTAPE 6 — Enchaînement et résumé
# =============================================================================
def main(model_names=None, overrides=None, quick=False, save_models=False):
    """
    Enchaîne les étapes 1 à 5 et écrit le résumé.

    Args:
        model_names: modèles à fine-tuner (clés de MODELS ou des remplacements).
        overrides: dict nom -> identifiant HuggingFace / dossier, pour ajouter ou remplacer un modèle.
        quick: test rapide du code (1 learning rate, 1 epoch, 1 seed).
        save_models: sauvegarder les modèles fine-tunés (seed 73).
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()                                                        # Étape 1
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[1] Matériel : {device_name} | précision mixte fp16 : {FP16 and device.type == 'cuda'}")
    if device.type == "cpu" and not quick:
        print("[!] Pas de GPU : le fine-tuning de BERT sur CPU prend plusieurs heures.")

    models = {**MODELS, **(overrides or {})}
    if model_names:
        models = {n: models[n] for n in model_names}

    print("[2] Tokenisation")                                                    # Étape 2
    d = load_data()
    all_inputs = {name: prepare_model_inputs(name, model_id, d) for name, model_id in models.items()}

    lrs = LR_GRID[:1] if quick else LR_GRID
    max_epochs = 1 if quick else MAX_EPOCHS
    seeds = SEEDS[:1] if quick else SEEDS
    grid = grid_search(models, d, all_inputs, device, lrs, max_epochs)          # Étape 4
    runs = final_runs(grid, d, all_inputs, device, seeds, max_epochs, save_models)   # Étape 5

    summary = runs.groupby("model").agg(
        val_macro_f1_mean=("val_macro_f1", "mean"), val_macro_f1_std=("val_macro_f1", "std"),
        test_macro_f1_mean=("test_macro_f1", "mean"), test_macro_f1_std=("test_macro_f1", "std"),
        test_micro_f1_mean=("test_micro_f1", "mean"), n_seeds=("seed", "count"))
    summary.to_csv(OUTPUT_DIR / "transformers_summary.csv")
    (OUTPUT_DIR / "data_info.json").write_text(json.dumps({
        "device": device_name, "models": models, "quick": quick,
        "token_stats": {n: all_inputs[n]["stats"] for n in models}}, indent=2), encoding="utf-8")

    print("\n[6] Résumé (macro-F1, moyenne ± écart-type sur les seeds)")
    for name, r in summary.iterrows():
        std = 0.0 if np.isnan(r["test_macro_f1_std"]) else r["test_macro_f1_std"]
        print(f"    {name:<10} val {r['val_macro_f1_mean']:.3f} | test {r['test_macro_f1_mean']:.3f} ± {std:.3f}")


def parse_overrides(items) -> dict:
    """Transforme ["nom=identifiant", ...] en dictionnaire."""
    out = {}
    for item in items or []:
        name, _, model_id = item.partition("=")
        if not model_id:
            raise ValueError(f"--model attend nom=identifiant, reçu : {item}")
        out[name] = model_id
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Étape 4 : fine-tuning BERT / PrivBERT (Grp 9).")
    parser.add_argument("--models", nargs="+", default=None,
                        help=f"Modèles à fine-tuner parmi {list(MODELS)} (et ceux de --model). Défaut : tous.")
    parser.add_argument("--model", action="append", default=None, metavar="NOM=ID",
                        help="Ajoute ou remplace un modèle : identifiant HuggingFace ou dossier local.")
    parser.add_argument("--save_models", action="store_true", help="Sauvegarde les modèles fine-tunés (seed 73).")
    parser.add_argument("--quick", action="store_true",
                        help="Test rapide du code : 1 learning rate, 1 epoch, 1 seed (résultats non significatifs).")
    args = parser.parse_args()
    main(args.models, parse_overrides(args.model), args.quick, args.save_models)
