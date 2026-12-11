"""
text_data.py — Préparation du texte pour le CNN (étape 3)
==========================================================

Rôle
----
Un réseau de neurones ne lit pas des mots mais des nombres. Ce module
transforme chaque segment en une suite d'identifiants de mots de longueur fixe,
puis en lots (batches) pour PyTorch :

    "We collect your email address."
        -> tokens   : ["we", "collect", "your", "email", "address"]
        -> ids      : [12, 57, 8, 230, 141, 0, 0, ..., 0]   (complété par des 0 jusqu'à MAX_LEN)
        -> le CNN remplace chaque id par son vecteur d'embedding (100 nombres)

Il fournit aussi :
    - le poids des exemples positifs de chaque catégorie (pos_weight), pour les catégories rares ;
    - le chargement des embeddings GloVe pour initialiser la couche d'embedding.

Règle : le vocabulaire est construit sur le TRAIN uniquement. Un mot qui
n'apparaît que dans la validation ou le test devient <unk> (mot inconnu),
comme le serait un mot nouveau dans une vraie politique.

Déroulé
-------
    Étape 1 : découpage du texte en mots (tokenisation)
    Étape 2 : vocabulaire (mot <-> identifiant)
    Étape 3 : encodage des segments en tenseurs de longueur fixe
    Étape 4 : lots PyTorch (DataLoader)
    Étape 5 : pondération des catégories rares (pos_weight)
    Étape 6 : embeddings GloVe

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""
import re
from collections import Counter

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

import cnn_config  # noqa: F401  (donne accès à 0_data_preparation)
from cnn_config import MAX_LEN, MIN_FREQ

PAD, UNK = "<pad>", "<unk>"     # identifiant 0 : remplissage ; identifiant 1 : mot inconnu


# =============================================================================
# ÉTAPE 1 — Tokenisation
# =============================================================================
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def tokenize(text: str) -> list:
    """
    Découpe un texte en mots, en minuscules.

    Garde les suites de lettres et de chiffres ("13", "cookies") et les formes
    avec apostrophe ("don't", "child's"). La ponctuation est ignorée.
    Les mots outils sont GARDÉS : pour un CNN, "do not track" ou "we do not
    share" n'ont pas le même sens sans "not".

    Args:
        text: texte d'un segment.

    Returns:
        list: liste de mots.
    """
    return TOKEN_PATTERN.findall(text.lower())


# =============================================================================
# ÉTAPE 2 — Vocabulaire
# =============================================================================
class Vocabulary:
    """
    Correspondance mot <-> identifiant entier, construite sur les textes du train.

    Attributes:
        itos: liste des mots ; itos[i] = mot d'identifiant i (« index to string »).
        stoi: dictionnaire mot -> identifiant (« string to index »).
    """

    def __init__(self, texts, min_freq: int = MIN_FREQ):
        """
        Compte les mots du train et garde ceux qui apparaissent au moins min_freq fois.

        Les mots trop rares (fautes de frappe, noms de sites uniques) sont exclus :
        le modèle ne pourrait rien apprendre de fiable sur eux. Ils deviennent <unk>.

        Args:
            texts: textes du train.
            min_freq: fréquence minimale d'un mot.
        """
        counts = Counter(token for text in texts for token in tokenize(text))
        kept = sorted(w for w, c in counts.items() if c >= min_freq)
        self.itos = [PAD, UNK] + kept
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.n_tokens_train = sum(counts.values())
        self.n_unique_train = len(counts)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: list) -> list:
        """Remplace chaque mot par son identifiant (1 = <unk> si absent du vocabulaire)."""
        return [self.stoi.get(t, 1) for t in tokens]


# =============================================================================
# ÉTAPE 3 — Encodage en tenseurs de longueur fixe
# =============================================================================
def encode_texts(texts, vocab: Vocabulary, max_len: int = MAX_LEN) -> torch.Tensor:
    """
    Transforme une liste de textes en tenseur d'identifiants (n_segments, max_len).

    Les segments plus longs sont tronqués (on garde le début, où se trouve en
    général l'essentiel) ; les plus courts sont complétés par des 0 (<pad>).
    Les embeddings de <pad> restent nuls (padding_idx=0 dans le modèle).

    Args:
        texts: textes à encoder.
        vocab: vocabulaire du train.
        max_len: longueur fixe.

    Returns:
        torch.Tensor: entiers (torch.long) de forme (n_segments, max_len).
    """
    ids = np.zeros((len(texts), max_len), dtype=np.int64)
    for i, text in enumerate(texts):
        seq = vocab.encode(tokenize(text))[:max_len]
        ids[i, :len(seq)] = seq
    return torch.from_numpy(ids)


def unknown_rate(ids: torch.Tensor) -> float:
    """Part des mots (hors remplissage) inconnus du vocabulaire : mesure le décalage train / test."""
    real = ids != 0
    return float(((ids == 1) & real).sum() / real.sum())


# =============================================================================
# ÉTAPE 4 — Lots PyTorch
# =============================================================================
def make_loader(ids: torch.Tensor, Y, batch_size: int, shuffle: bool, seed: int = 0) -> DataLoader:
    """
    Regroupe segments et étiquettes en lots pour l'entraînement ou la prédiction.

    shuffle=True pour l'entraînement : l'ordre des segments change à chaque epoch
    (sinon le modèle verrait toujours les mêmes politiques à la suite).
    Le générateur est initialisé avec la seed : le même ordre à chaque exécution.

    Args:
        ids: tenseur d'identifiants (n, max_len).
        Y: matrice multi-label (n, 10).
        batch_size: nombre de segments par lot.
        shuffle: mélanger l'ordre à chaque epoch.
        seed: graine du mélange.

    Returns:
        DataLoader: itérable de lots (ids, Y).
    """
    dataset = TensorDataset(ids, torch.as_tensor(np.asarray(Y), dtype=torch.float32))
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


# =============================================================================
# ÉTAPE 5 — Pondération des catégories rares
# =============================================================================
def compute_pos_weight(Y_train) -> torch.Tensor:
    """
    Poids des exemples positifs de chaque catégorie : nombre de négatifs / nombre de positifs.

    Avec BCEWithLogitsLoss(pos_weight=...), rater un segment Do Not Track (24 positifs
    pour 2 505 négatifs dans le train) coûte environ 100 fois plus cher que de
    prédire Do Not Track à tort. C'est l'équivalent de class_weight="balanced"
    de l'étape 1, qui avait nettement aidé les modèles linéaires.

    Args:
        Y_train: matrice multi-label du train (n, 10).

    Returns:
        torch.Tensor: un poids par catégorie (10,).
    """
    Y = np.asarray(Y_train)
    pos = Y.sum(axis=0)
    neg = len(Y) - pos
    return torch.tensor(neg / np.maximum(pos, 1), dtype=torch.float32)


# =============================================================================
# ÉTAPE 6 — Embeddings GloVe
# =============================================================================
def load_glove(path, vocab: Vocabulary, dim: int, seed: int = 0):
    """
    Construit la matrice d'embeddings initiale à partir d'un fichier GloVe.

    Chaque ligne du fichier GloVe : un mot puis ses `dim` coordonnées.
    Pour chaque mot de NOTRE vocabulaire :
        - présent dans GloVe -> son vecteur GloVe ;
        - absent (mot rare, jargon) -> vecteur aléatoire de même échelle ;
        - <pad> -> vecteur nul.
    Seules les lignes des mots du vocabulaire sont converties (lecture plus rapide).

    Args:
        path: chemin de glove.6B.100d.txt.
        vocab: vocabulaire du train.
        dim: dimension des vecteurs (100).
        seed: graine pour les vecteurs aléatoires des mots absents.

    Returns:
        tuple: (matrice torch.float32 (len(vocab), dim), part du vocabulaire trouvée dans GloVe).
    """
    rng = np.random.default_rng(seed)
    found = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            word, rest = line.split(" ", 1)
            if word in vocab.stoi:
                vector = np.asarray(rest.split(), dtype=np.float32)
                if vector.shape[0] == dim:
                    found[vocab.stoi[word]] = vector

    if not found:
        raise ValueError(f"Aucun mot du vocabulaire trouvé dans {path} (mauvais fichier ou mauvaise dimension ?)")
    scale = np.std(np.stack(list(found.values())))         # même échelle que les vecteurs GloVe
    matrix = rng.normal(0.0, scale, size=(len(vocab), dim)).astype(np.float32)
    for idx, vector in found.items():
        matrix[idx] = vector
    matrix[0] = 0.0                                          # <pad>
    coverage = len(found) / (len(vocab) - 2)                 # hors <pad> et <unk>
    return torch.from_numpy(matrix), coverage
