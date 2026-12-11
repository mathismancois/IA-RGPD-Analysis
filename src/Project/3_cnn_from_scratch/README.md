# Étape 3 — CNN texte entraîné from scratch (PyTorch)

**Question :** un réseau qui lit les mots dans l'ordre (groupes de 3 à 5 mots consécutifs) fait-il mieux que le TF-IDF de l'étape 1 ? Et des embeddings pré-entraînés (GloVe) aident-ils un modèle qui n'a que 2 529 segments pour apprendre ?

## Installation

1. **PyTorch avec CUDA** : choisir la commande adaptée à votre carte et à votre version de CUDA sur [pytorch.org](https://pytorch.org/get-started/locally/), puis vérifier :
   ```bash
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```
   Le code détecte le GPU automatiquement (`DEVICE = "auto"` dans `cnn_config.py`) et fonctionne aussi sur CPU, plus lentement.
2. **GloVe** (optionnel, pour les variantes `glove_*`) : télécharger [glove.6B.zip](https://nlp.stanford.edu/data/glove.6B.zip) (≈ 820 Mo), puis placer `glove.6B.100d.txt` dans `data/glove/` à la racine du dépôt. Sans ce fichier, seule la variante à embeddings aléatoires est entraînée.

## Ordre d'exécution

Prérequis : étape 0 (split) et étape 1 (référence TF-IDF + LogReg dans `results.csv`).

```bash
python train_cnn.py              # grille + 3 seeds pour chaque variante (GPU : quelques minutes)
python analysis_cnn.py           # figures
python train_cnn.py --quick      # test rapide du code : 1 configuration, 2 epochs, 1 seed
```

## Démarche

| Étape | Ce qui est fait | Données |
| --- | --- | --- |
| Vocabulaire | Mots apparaissant au moins 2 fois ; les autres deviennent `<unk>` ; segments tronqués / complétés à 256 mots | train |
| Grille | 8 configurations (lr × dropout × filtres) pour chaque variante d'embeddings, seed 73, early stopping | notée sur la validation (macro-F1 au seuil 0.5) |
| Runs finaux | Meilleure configuration de chaque variante relancée avec les seeds 73, 74, 75 | seuils réglés sur la validation, mesure sur le test (`evaluation.py`) |
| Résumé | Moyenne ± écart-type de la macro-F1 sur les 3 seeds | test |

### Le modèle (`cnn_model.py`)

```
ids (B, 256) → Embedding (B, 256, 100) → Conv1d tailles 3, 4, 5 (F filtres chacune) → ReLU
→ max sur la longueur → concaténation (B, 3F) → Dropout → Linear (B, 10 logits)
```

Perte : `BCEWithLogitsLoss` avec `pos_weight` = négatifs / positifs par catégorie (l'équivalent de `class_weight="balanced"` à l'étape 1). Optimiseur : Adam. Arrêt après 5 epochs sans progrès de la macro-F1 de validation, avec retour aux meilleurs poids.

### Variantes d'embeddings

| Variante | Initialisation | Pendant l'entraînement |
| --- | --- | --- |
| `random` | aléatoire | appris (100 % from scratch) |
| `glove_finetune` | GloVe 100d | ajusté |
| `glove_frozen` | GloVe 100d | gelé (seuls les filtres et la sortie apprennent) |

### Grille (`cnn_config.py`)

| Hyperparamètre | Valeurs | Fixe |
| --- | --- | --- |
| learning rate | 1e-3, 3e-4 | batch 32, 40 epochs max, patience 5 |
| dropout | 0.3, 0.5 | filtres de tailles 3, 4, 5 |
| filtres par taille | 100, 200 | embeddings 100d, 256 mots max |

## Reproductibilité

Toutes les sources de hasard sont fixées (`set_seed`), et les convolutions GPU sont forcées en mode déterministe : la même seed donne le même modèle au bit près.

## Fichiers

| Fichier | Rôle |
| --- | --- |
| `cnn_config.py` | Accès à l'étape 0, chemins, matériel, tous les hyperparamètres |
| `text_data.py` | Tokenisation, vocabulaire, encodage, DataLoader, `pos_weight`, chargement GloVe |
| `cnn_model.py` | Architecture `TextCNN` |
| `train_cnn.py` | Boucle d'entraînement, early stopping, grille, runs finaux, évaluation |
| `analysis_cnn.py` | 4 figures à partir des résultats |

## Sorties

| Emplacement | Contenu |
| --- | --- |
| `results/3_cnn/grid_results.csv` | toutes les configurations testées et leur macro-F1 de validation |
| `results/3_cnn/final_runs.csv`, `cnn_summary.csv` | runs finaux par seed ; moyenne ± écart-type par variante |
| `results/3_cnn/training_curves.csv` | perte et macro-F1 par epoch de chaque run final |
| `results/3_cnn/predictions/` | probabilités val/test et seuils de chaque run final (`.npz`) |
| `results/3_cnn/models/` | poids du modèle (seed 73) et vocabulaire de chaque variante (`.pt`) |
| `results/results.csv` | lignes `3_cnn` (une par variante, seed et ensemble) |
| `figures/3_cnn/` | `01_grid_search` … `04_f1_per_category` |
