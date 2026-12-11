"""
cnn_model.py — Architecture du CNN texte (étape 3)
===================================================

Rôle
----
Définir le réseau TextCNN (Kim, 2014, « Convolutional Neural Networks for
Sentence Classification »), adapté au multi-label à 10 catégories.

Idée
----
Un filtre de taille 3 glisse sur le segment et regarde 3 mots consécutifs à
la fois. Pendant l'entraînement, chaque filtre apprend à réagir à un motif :
« do not track », « opt out of », « third party advertisers »... Le
max-pooling garde, pour chaque filtre, sa réaction la plus forte n'importe où
dans le segment : peu importe où le motif apparaît, il est détecté.
C'est ce que le TF-IDF ne sait pas faire : il ignore l'ordre des mots
(au-delà des bigrammes) et ne généralise pas d'un mot à un synonyme.

Architecture (pour un lot de B segments de L mots)
--------------------------------------------------
    ids (B, L)
      -> Embedding                   (B, L, 100)     chaque mot devient un vecteur
      -> transposition               (B, 100, L)     format attendu par Conv1d
      -> Conv1d tailles 3, 4, 5      3 x (B, F, L-k+1)   F filtres par taille
      -> ReLU puis max sur L         3 x (B, F)      réaction maximale de chaque filtre
      -> concaténation               (B, 3F)
      -> Dropout                     (B, 3F)         éteint des neurones au hasard (régularisation)
      -> Linear                      (B, 10)         un score (logit) par catégorie
La sigmoïde n'est PAS dans le modèle : BCEWithLogitsLoss l'applique elle-même
(plus stable numériquement). Pour obtenir des probabilités : torch.sigmoid(logits).

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from cnn_config import FILTER_SIZES


class TextCNN(nn.Module):
    """
    CNN texte multi-label.

    Args:
        vocab_size: nombre de mots du vocabulaire (taille de la table d'embeddings).
        embedding_dim: dimension des vecteurs de mots.
        n_filters: nombre de filtres pour CHAQUE taille de filtre.
        n_classes: nombre de catégories (sorties).
        dropout: probabilité d'éteindre un neurone avant la couche de sortie.
        filter_sizes: tailles des filtres (nombre de mots consécutifs regardés).
        pretrained: matrice d'embeddings initiale (GloVe), ou None pour une initialisation aléatoire.
        freeze: si True, les embeddings ne sont pas modifiés pendant l'entraînement.
    """

    def __init__(self, vocab_size: int, embedding_dim: int, n_filters: int, n_classes: int = 10,
                 dropout: float = 0.5, filter_sizes=FILTER_SIZES, pretrained: torch.Tensor = None,
                 freeze: bool = False):
        super().__init__()
        # --- Embeddings ----------------------------------------------------------
        # padding_idx=0 : le vecteur de <pad> reste nul et n'est jamais mis à jour
        if pretrained is not None:
            self.embedding = nn.Embedding.from_pretrained(pretrained, freeze=freeze, padding_idx=0)
        else:
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)

        # --- Une convolution 1D par taille de filtre ---------------------------------
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=embedding_dim, out_channels=n_filters, kernel_size=k)
            for k in filter_sizes
        ])

        # --- Régularisation et sortie ------------------------------------------------
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(n_filters * len(filter_sizes), n_classes)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """
        Calcule un score (logit) par catégorie pour chaque segment du lot.

        Args:
            ids: identifiants des mots, forme (B, L).

        Returns:
            torch.Tensor: logits, forme (B, n_classes).
        """
        x = self.embedding(ids)              # (B, L, D)
        x = x.transpose(1, 2)                # (B, D, L) : Conv1d glisse sur la dernière dimension
        # Pour chaque taille : convolution -> ReLU -> maximum sur toute la longueur du segment
        pooled = [F.relu(conv(x)).max(dim=2).values for conv in self.convs]   # 3 x (B, F)
        features = self.dropout(torch.cat(pooled, dim=1))                     # (B, 3F)
        return self.fc(features)                                              # (B, n_classes)


def count_parameters(model: nn.Module) -> dict:
    """Nombre de paramètres total et entraînables (un GloVe gelé n'est pas entraînable)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
