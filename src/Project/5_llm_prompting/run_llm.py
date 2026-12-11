"""
run_llm.py — Étape 5 : classification par un LLM en zero-shot et few-shot
=========================================================================

Question de l'étape
-------------------
Faut-il encore annoter des données et entraîner un modèle ? Un LLM généraliste,
à qui on décrit simplement la tâche (zero-shot) ou à qui on montre quelques
exemples (few-shot), fait-il aussi bien que les modèles entraînés sur 2 529 segments ?

Déroulé
-------
    Étape 1 : données (le train ne sert qu'à fournir les exemples few-shot)
    Étape 2 : chargement du LLM quantifié en 4 bits
    Étape 3 : construction des prompts de chaque configuration
    Étape 4 : génération par lots, avec sauvegarde au fil de l'eau (reprise possible)
    Étape 5 : lecture des réponses et évaluation commune
    Étape 6 : résumé ; configuration retenue sur la validation

Différences avec les étapes 1 à 4
---------------------------------
    - Aucun entraînement : les poids du LLM ne changent pas.
    - Le LLM répond directement « oui / non » pour chaque catégorie (une liste) :
      pas de probabilités, donc pas de seuils à régler. On utilise evaluate()
      et non evaluate_with_validation().
    - La validation sert à choisir le prompt et le nombre d'exemples ; le test
      donne le chiffre final, comparable à tous les autres modèles.
    - Une réponse illisible ou contenant une catégorie inventée compte comme
      « aucune catégorie » (donc comme une erreur), et son taux est rapporté.

Sorties (results/5_llm/)
------------------------
    responses/<config>_<split>.jsonl   réponses brutes du LLM, une ligne par segment
    prompts/<config>.txt               un prompt complet de chaque configuration (lisible)
    llm_summary.csv                    macro/micro-F1, taux de réponses invalides, temps par segment
    results/results.csv                lignes "5_llm" (une par configuration et ensemble)

Utilisation
-----------
    python run_llm.py                          # toutes les configurations, val puis test (GPU : ~1 à 2 h)
    python run_llm.py --configs zs_definitions fs_k3
    python run_llm.py --splits val             # seulement la validation (choix du prompt)
    python run_llm.py --limit 20               # essai sur 20 segments (non enregistré dans results.csv)
    python run_llm.py --dry_run                # construit et enregistre les prompts, sans charger le modèle
Un run interrompu (Ctrl+C, coupure) reprend là où il s'était arrêté : relancer la même commande.

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""

# =============================================================================
# IMPORTS
# =============================================================================
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

import llm_config  # noqa: F401  (doit être importé avant les modules de l'étape 0)
from evaluation import evaluate
from llm_config import (CONFIGS, ENABLE_THINKING, MAX_BATCH_SIZE, MAX_NEW_TOKENS, MODEL_ID, MODEL_SHORT,
                        OUTPUT_DIR, QUANTIZATION, SEED, STEP_NAME, TOKENS_PER_BATCH)
from prompts import build_messages, parse_response, select_examples
from train_test_policies_splitting import get_xy, load_split


# =============================================================================
# ÉTAPE 1 — Données
# =============================================================================
def load_data() -> dict:
    """Split de l'étape 0 : DataFrames et matrices multi-label des trois ensembles."""
    train, val, test = load_split()
    return {"train": train, "val": val, "test": test,
            "Y_val": get_xy(val)[1], "Y_test": get_xy(test)[1]}


# =============================================================================
# ÉTAPE 2 — Chargement du LLM
# =============================================================================
def load_model(model_id: str, quantization: str):
    """
    Charge le tokenizer et le LLM, quantifié si demandé.

    Quantification (bitsandbytes) : les poids sont stockés sur 4 (ou 8) bits et
    décompressés à la volée pendant le calcul, fait en fp16. device_map="auto"
    place le modèle sur le GPU.
    padding_side="left" : pour générer par lots, les prompts plus courts sont complétés
    À GAUCHE, afin que la génération commence au même endroit pour tous.

    Args:
        model_id: identifiant HuggingFace ou dossier local.
        quantization: "4bit", "8bit" ou "none".

    Returns:
        tuple: (tokenizer, modèle en mode évaluation).
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs = {"dtype": torch.float16 if torch.cuda.is_available() else torch.float32}
    if quantization in ("4bit", "8bit"):
        if not torch.cuda.is_available():
            raise RuntimeError("La quantification bitsandbytes demande un GPU NVIDIA. "
                               "Sur CPU, utiliser --quantization none (très lent pour un 8B).")
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = (
            BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.float16)
            if quantization == "4bit" else BitsAndBytesConfig(load_in_8bit=True))
        kwargs["device_map"] = "auto"
    elif torch.cuda.is_available():
        kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    return tokenizer, model


# =============================================================================
# ÉTAPE 3 — Prompts
# =============================================================================
def render_prompt(messages: list, tokenizer) -> str:
    """
    Transforme une conversation en texte d'entrée du modèle, avec son « chat template »
    (balises propres à chaque famille de modèles), terminé par le début de la réponse
    de l'assistant. Sans tokenizer (--dry_run), produit une version lisible.
    """
    if tokenizer is None:
        return "\n\n".join(f"### {m['role'].upper()}\n{m['content']}" for m in messages) + "\n\n### ASSISTANT\n"
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=ENABLE_THINKING)


def build_prompts(config: dict, segments: pd.DataFrame, train: pd.DataFrame, tokenizer) -> list:
    """
    Construit le prompt de chaque segment pour une configuration.

    Les exemples few-shot sont tirés une fois du train, puis réutilisés pour tous
    les segments : seule la dernière question change d'un prompt à l'autre.

    Returns:
        list: un texte de prompt par segment.
    """
    examples = select_examples(train, config["k"])
    return [render_prompt(build_messages(text, config["prompt"], examples), tokenizer)
            for text in segments["text"]]


def save_prompt_example(name: str, prompt: str):
    """Enregistre un prompt complet (le premier segment) pour le relire ou le montrer."""
    folder = OUTPUT_DIR / "prompts"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.txt").write_text(prompt, encoding="utf-8")


# =============================================================================
# ÉTAPE 4 — Génération par lots, avec reprise
# =============================================================================
def read_done(path) -> dict:
    """Réponses déjà générées lors d'un run précédent : {indice du segment: ligne}."""
    if not path.exists():
        return {}
    done = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            done[row["idx"]] = row
    return done


@torch.no_grad()
def generate_all(prompts: list, tokenizer, model, out_path, label: str) -> dict:
    """
    Génère la réponse de chaque prompt, en écrivant chaque réponse dès qu'elle est prête.

    Étapes :
        1. relire les réponses déjà présentes dans out_path (reprise après interruption) ;
        2. trier les prompts restants par longueur : un lot regroupe des prompts de
           taille proche, donc peu de remplissage inutile ;
        3. taille de lot = TOKENS_PER_BATCH / longueur des prompts (bornée par
           MAX_BATCH_SIZE) : moins de prompts à la fois quand ils sont longs (few-shot) ;
        4. génération déterministe (do_sample=False : toujours le jeton le plus probable) ;
        5. si la mémoire GPU manque, le lot est coupé en deux et relancé.

    Args:
        prompts: textes des prompts, dans l'ordre des segments.
        tokenizer, model: sortie de load_model().
        out_path: fichier JSONL des réponses.
        label: nom affiché dans la progression.

    Returns:
        dict: {indice: {"idx", "response", "seconds"}} pour tous les segments.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = read_done(out_path)
    todo = [i for i in range(len(prompts)) if i not in done]
    if not todo:
        return done

    lengths = {i: len(tokenizer(prompts[i])["input_ids"]) for i in todo}
    todo.sort(key=lambda i: lengths[i])
    device = next(model.parameters()).device
    start, n_done = time.time(), 0

    with open(out_path, "a", encoding="utf-8") as f:
        pos = 0
        batch_size = None
        while pos < len(todo):
            longest = lengths[todo[min(pos + MAX_BATCH_SIZE, len(todo)) - 1]]
            if batch_size is None:
                batch_size = int(np.clip(TOKENS_PER_BATCH // max(longest, 1), 1, MAX_BATCH_SIZE))
            idx = todo[pos:pos + batch_size]
            enc = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True).to(device)
            t0 = time.time()
            try:
                out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                     pad_token_id=tokenizer.pad_token_id)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if batch_size == 1:
                    raise
                batch_size = max(1, batch_size // 2)          # lot trop gros : on le coupe en deux
                print(f"    [!] mémoire GPU insuffisante : lots de {batch_size} prompts")
                continue
            seconds = (time.time() - t0) / len(idx)
            # Ne garder que les jetons GÉNÉRÉS (après le prompt)
            texts = tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for i, text in zip(idx, texts):
                row = {"idx": i, "response": text.strip(), "seconds": seconds}
                done[i] = row
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            pos += len(idx)
            n_done += len(idx)
            batch_size = None if len(idx) == batch_size else batch_size
            if n_done % 100 < len(idx) or pos == len(todo):
                rate = (time.time() - start) / n_done
                print(f"    {label} : {len(done)}/{len(prompts)} segments "
                      f"({rate:.2f} s/segment, reste ≈ {rate * (len(todo) - pos) / 60:.0f} min)")
    return done


# =============================================================================
# ÉTAPE 5 — Lecture des réponses et évaluation commune
# =============================================================================
def evaluate_config(name: str, config: dict, split: str, Y_true: np.ndarray, responses: dict,
                    model_id: str, quantization: str, save: bool) -> dict:
    """
    Lit les réponses, construit les prédictions 0/1 et les évalue avec evaluation.py.

    Returns:
        dict: ligne de résumé (macro/micro-F1, taux de réponses invalides, temps par segment).
    """
    parsed = [parse_response(responses[i]["response"]) for i in range(len(Y_true))]
    Y_pred = np.array([p["vector"] for p in parsed])
    invalid = float(np.mean([not p["valid"] for p in parsed]))
    seconds = float(np.mean([responses[i]["seconds"] for i in range(len(Y_true))]))
    row = evaluate(Y_true, Y_pred, model_name=f"{MODEL_SHORT}_{name}", step=STEP_NAME, split=split,
                   params={**config, "model_id": model_id, "quantization": quantization,
                           "invalid_rate": round(invalid, 4), "seconds_per_segment": round(seconds, 3)},
                   seed=SEED, notes=f"{config['prompt']}, k={config['k']}", save=save, verbose=False)
    return {"config": name, "prompt": config["prompt"], "k": config["k"], "split": split,
            "n_segments": len(Y_true), "macro_f1": row["macro_f1"], "micro_f1": row["micro_f1"],
            "invalid_rate": invalid, "seconds_per_segment": seconds}


# =============================================================================
# ÉTAPE 6 — Enchaînement
# =============================================================================
def main(config_names, splits, limit=None, dry_run=False, model_id=MODEL_ID, quantization=QUANTIZATION):
    """
    Enchaîne les étapes 1 à 5 pour chaque ensemble et chaque configuration.

    Args:
        config_names: configurations à évaluer (clés de CONFIGS).
        splits: ensembles à évaluer, dans l'ordre ("val" puis "test").
        limit: n'évaluer que les `limit` premiers segments (essai ; rien n'est enregistré dans results.csv).
        dry_run: construire et enregistrer les prompts sans charger le modèle.
        model_id: identifiant du LLM.
        quantization: "4bit", "8bit" ou "none".
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    d = load_data()                                                             # Étape 1

    if dry_run:                                                                 # Étape 3 seule
        for name in config_names:
            prompts = build_prompts(CONFIGS[name], d["val"].head(1), d["train"], None)
            save_prompt_example(name, prompts[0])
            print(f"    {name:<16} prompt de {len(prompts[0].split())} mots -> prompts/{name}.txt")
        return

    print(f"[2] Chargement de {model_id} ({quantization})...")                 # Étape 2
    tokenizer, model = load_model(model_id, quantization)
    if torch.cuda.is_available():
        print(f"    GPU : {torch.cuda.get_device_name(0)} | mémoire utilisée "
              f"{torch.cuda.memory_allocated() / 1e9:.1f} Go")

    rows = []
    suffix = f"_limit{limit}" if limit else ""
    for split in splits:
        segments = d[split].head(limit) if limit else d[split]
        Y_true = d[f"Y_{split}"][:len(segments)]
        for name in config_names:
            config = CONFIGS[name]
            prompts = build_prompts(config, segments, d["train"], tokenizer)   # Étape 3
            save_prompt_example(name, prompts[0])
            n_tokens = len(tokenizer(prompts[0])["input_ids"])
            print(f"\n[4] {name} ({config['prompt']}, k={config['k']}) sur {split} : "
                  f"{len(prompts)} segments, prompt ≈ {n_tokens} jetons")
            responses = generate_all(prompts, tokenizer, model,                # Étape 4
                                     OUTPUT_DIR / "responses" / f"{name}_{split}{suffix}.jsonl", name)
            row = evaluate_config(name, config, split, Y_true, responses,      # Étape 5
                                  model_id, quantization, save=not limit)
            rows.append(row)
            print(f"    -> macro-F1 {row['macro_f1']:.3f} | micro-F1 {row['micro_f1']:.3f} | "
                  f"réponses invalides {row['invalid_rate']:.1%}")

    summary = pd.DataFrame(rows)
    if not limit:
        path = OUTPUT_DIR / "llm_summary.csv"
        if path.exists():                       # garder les configurations évaluées lors d'autres runs
            old = pd.read_csv(path)
            old = old[~old.set_index(["config", "split"]).index.isin(summary.set_index(["config", "split"]).index)]
            summary = pd.concat([old, summary], ignore_index=True)
        summary.to_csv(path, index=False)

    print("\n[6] Résumé (macro-F1)")
    print(summary.pivot_table(index="config", columns="split", values="macro_f1").round(3).to_string())
    val = summary[summary["split"] == "val"]
    if not val.empty:
        best = val.loc[val["macro_f1"].idxmax(), "config"]
        print(f"Configuration retenue sur la VALIDATION : {best}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Étape 5 : LLM zero-shot / few-shot (Grp 9).")
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS),
                        help="Configurations à évaluer. Défaut : toutes.")
    parser.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"],
                        help="Ensembles évalués. Défaut : val puis test.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Essai sur les N premiers segments (résultats non enregistrés dans results.csv).")
    parser.add_argument("--dry_run", action="store_true", help="Construit les prompts sans charger le modèle.")
    parser.add_argument("--model_id", default=MODEL_ID, help=f"LLM à utiliser. Défaut : {MODEL_ID}")
    parser.add_argument("--quantization", default=QUANTIZATION, choices=["4bit", "8bit", "none"],
                        help=f"Quantification. Défaut : {QUANTIZATION}")
    args = parser.parse_args()
    main(args.configs, args.splits, args.limit, args.dry_run, args.model_id, args.quantization)
