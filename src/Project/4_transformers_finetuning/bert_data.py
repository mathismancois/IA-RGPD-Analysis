"""
bert_data.py — Préparation du texte pour BERT / PrivBERT (étape 4)
==================================================================

Rôle
----
Transformer les segments en entrées d'un transformer, avec le tokenizer
fourni par chaque modèle pré-entraîné.

Différence avec le CNN (étape 3)
--------------------------------
Le CNN avait son propre vocabulaire de mots entiers, construit sur le train.
Un transformer pré-entraîné impose SON tokenizer, en sous-mots :
    "unsubscribe" -> ["un", "##sub", "##scribe"]          (BERT, WordPiece)
    "unsubscribe" -> ["Ġunsub", "scribe"]                (RoBERTa / PrivBERT, BPE)
Il n'y a donc plus de mot inconnu : tout mot se découpe en morceaux connus.
Le tokenizer ajoute aussi des jetons spéciaux ([CLS] ... [SEP] pour BERT,
<s> ... </s> pour RoBERTa) ; la représentation du premier jeton sert à classer.

Chaque segment donne deux suites de même longueur :
    input_ids      : identifiants des sous-mots
    attention_mask : 1 sur les vrais jetons, 0 sur le remplissage (ignoré par l'attention)

Remplissage dynamique : chaque lot est complété seulement jusqu'à la longueur
de SON plus long segment (et non jusqu'à 256) : beaucoup moins de calcul,
car la plupart des segments font moins de 100 jetons.

Déroulé
-------
    Étape 1 : chargement du tokenizer d'un modèle
    Étape 2 : tokenisation des segments
    Étape 3 : jeu de données et lots PyTorch (remplissage dynamique)
    Étape 4 : pondération des catégories rares

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

import bert_config  # noqa: F401  (donne accès à 0_data_preparation)
from bert_config import MAX_LEN, TOKENIZER_FALLBACK


# =============================================================================
# ÉTAPE 1 — Tokenizer
# =============================================================================
def load_tokenizer(name: str, model_id: str):
    """
    Charge le tokenizer associé à un modèle pré-entraîné.

    Si le dépôt du modèle n'en fournit pas, utilise le tokenizer de secours
    (TOKENIZER_FALLBACK, ex. roberta-base pour PrivBERT).

    Args:
        name: nom court du modèle ("bert", "privbert").
        model_id: identifiant HuggingFace ou dossier local.

    Returns:
        tokenizer HuggingFace (version « fast »).
    """
    try:
        return AutoTokenizer.from_pretrained(model_id)
    except (OSError, ValueError):
        if name in TOKENIZER_FALLBACK:
            print(f"[!] Tokenizer absent de {model_id} : utilisation de {TOKENIZER_FALLBACK[name]}")
            return AutoTokenizer.from_pretrained(TOKENIZER_FALLBACK[name])
        raise


# =============================================================================
# ÉTAPE 2 — Tokenisation
# =============================================================================
def tokenize(tokenizer, texts, max_len: int = MAX_LEN) -> dict:
    """
    Tokenise une liste de segments, tronqués à max_len jetons (sans remplissage ici).

    Args:
        tokenizer: tokenizer du modèle.
        texts: textes des segments.
        max_len: nombre maximal de jetons, jetons spéciaux compris.

    Returns:
        dict: "input_ids" (liste de listes d'entiers) et "truncated_share"
        (part des segments coupés à max_len).
    """
    full = tokenizer(list(texts), truncation=False, add_special_tokens=True)["input_ids"]
    truncated = float(np.mean([len(ids) > max_len for ids in full]))
    enc = tokenizer(list(texts), truncation=True, max_length=max_len, add_special_tokens=True)
    return {"input_ids": enc["input_ids"], "truncated_share": truncated,
            "mean_tokens": float(np.mean([len(ids) for ids in full]))}


# =============================================================================
# ÉTAPE 3 — Jeu de données et lots
# =============================================================================
class SegmentDataset(Dataset):
    """Associe à chaque segment ses identifiants de jetons et sa ligne de la matrice multi-label."""

    def __init__(self, input_ids: list, Y):
        self.input_ids = input_ids
        self.Y = torch.as_tensor(np.asarray(Y), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, i: int):
        return self.input_ids[i], self.Y[i]


def make_collate(pad_id: int):
    """
    Fonction qui assemble un lot : complète chaque segment avec pad_id jusqu'à la
    longueur du plus long segment DU LOT, et construit le masque d'attention.

    Args:
        pad_id: identifiant du jeton de remplissage du tokenizer.
    """
    def collate(batch):
        ids, Y = zip(*batch)
        length = max(len(x) for x in ids)
        input_ids = torch.full((len(ids), length), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(ids), length), dtype=torch.long)
        for i, x in enumerate(ids):
            input_ids[i, :len(x)] = torch.tensor(x, dtype=torch.long)
            attention_mask[i, :len(x)] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}, torch.stack(Y)
    return collate


def make_loader(input_ids: list, Y, tokenizer, batch_size: int, shuffle: bool, seed: int = 0) -> DataLoader:
    """
    Lots PyTorch avec remplissage dynamique.

    Args:
        input_ids: identifiants de jetons de chaque segment (sortie de tokenize()).
        Y: matrice multi-label (n, 10).
        tokenizer: tokenizer du modèle (pour l'identifiant de remplissage).
        batch_size: segments par lot.
        shuffle: mélanger à chaque epoch (entraînement).
        seed: graine du mélange.

    Returns:
        DataLoader: lots ({"input_ids", "attention_mask"}, Y).
    """
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(SegmentDataset(input_ids, Y), batch_size=batch_size, shuffle=shuffle,
                      generator=generator, collate_fn=make_collate(tokenizer.pad_token_id))


# =============================================================================
# ÉTAPE 4 — Pondération des catégories rares
# =============================================================================
def compute_pos_weight(Y_train) -> torch.Tensor:
    """
    Poids des positifs de chaque catégorie = négatifs / positifs (identique à l'étape 3).
    Rater un segment d'une catégorie rare coûte plus cher que de la prédire à tort.
    """
    Y = np.asarray(Y_train)
    pos = Y.sum(axis=0)
    return torch.tensor((len(Y) - pos) / np.maximum(pos, 1), dtype=torch.float32)
