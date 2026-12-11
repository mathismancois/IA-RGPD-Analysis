# Étape 4 — Fine-tuning de BERT et PrivBERT

**Question :** un modèle pré-entraîné sur des milliards de mots (BERT) fait-il mieux que le TF-IDF et le CNN ? Et un modèle pré-entraîné **sur des politiques de confidentialité** (PrivBERT) fait-il mieux qu'un modèle généraliste ?

## Installation

1. **PyTorch avec CUDA** (comme à l'étape 3) et la bibliothèque `transformers` :
   ```bash
   pip install transformers
   python -c "import torch; print(torch.cuda.is_available())"
   ```
2. Les modèles sont **téléchargés automatiquement** depuis HuggingFace au premier lancement (≈ 440 Mo chacun), puis gardés en cache (`~/.cache/huggingface`).

| Nom | Identifiant HuggingFace | Pré-entraînement |
| --- | --- | --- |
| `bert` | `bert-base-uncased` | anglais général (Wikipedia + livres), 110 M de paramètres |
| `privbert` | `mukund/privbert` | RoBERTa base ré-entraîné sur ~1 million de politiques de confidentialité (PrivaSeer) |

## Ordre d'exécution

Prérequis : étape 0 (split). Les étapes 1 à 3 sont nécessaires pour que la figure de synthèse soit complète (sinon les modèles absents sont omis).

```bash
python train_bert.py             # grille de lr + 3 seeds, BERT et PrivBERT (GPU 8-12 Go : ~30 à 60 min)
python analysis_bert.py          # figures, dont la comparaison de toutes les étapes
```

Options utiles :

```bash
python train_bert.py --quick                 # test du code : 1 lr, 1 epoch, 1 seed (quelques minutes)
python train_bert.py --models privbert       # un seul modèle
python train_bert.py --save_models           # garde les modèles fine-tunés (seed 73, ~440 Mo chacun)
python train_bert.py --model legalbert=nlpaueb/legal-bert-base-uncased   # ajouter un modèle
```

**Mémoire GPU insuffisante** (`CUDA out of memory`) : dans `bert_config.py`, passer `BATCH_SIZE = 8` et `GRAD_ACCUMULATION = 2` (même batch effectif de 16).

## Démarche

| Étape | Ce qui est fait | Données |
| --- | --- | --- |
| Tokenisation | Tokenizer de chaque modèle (sous-mots), 256 jetons max, remplissage dynamique par lot | — |
| Grille | learning rate ∈ {2e-5, 3e-5, 5e-5}, seed 73, early stopping | notée sur la validation (macro-F1 au seuil 0.5) |
| Runs finaux | Meilleur learning rate de chaque modèle relancé avec les seeds 73, 74, 75 | seuils réglés sur la validation, mesure sur le test (`evaluation.py`) |
| Résumé | Moyenne ± écart-type de la macro-F1 sur les 3 seeds | test |

### Fine-tuning (`train_bert.py`)

| Élément | Choix | Pourquoi |
| --- | --- | --- |
| Tête de classification | 10 sorties, une par catégorie (multi-label) | ajoutée au modèle pré-entraîné, initialisée au hasard |
| Perte | `BCEWithLogitsLoss` avec `pos_weight` = négatifs / positifs | même pondération des catégories rares qu'à l'étape 3 |
| Optimiseur | AdamW, weight decay 0.01 (sauf biais et LayerNorm) | standard pour BERT |
| Learning rate | warmup linéaire sur 10 % des pas, puis décroissance linéaire | ne pas abîmer d'emblée le modèle pré-entraîné |
| Précision | mixte fp16 sur GPU (`torch.autocast` + `GradScaler`) | ~2x moins de mémoire, plus rapide |
| Stabilité | écrêtage des gradients à 1.0 | évite les mises à jour trop brutales |
| Arrêt | 6 epochs max, patience 2 sur la macro-F1 de validation | le fine-tuning converge vite |

## Fichiers

| Fichier | Rôle |
| --- | --- |
| `bert_config.py` | Modèles comparés, chemins, matériel, tous les hyperparamètres |
| `bert_data.py` | Tokenizer, tokenisation, lots avec remplissage dynamique, `pos_weight` |
| `train_bert.py` | Boucle de fine-tuning, grille, runs finaux, évaluation commune |
| `analysis_bert.py` | 4 figures, dont l'échelle de tous les modèles du projet |

## Sorties

| Emplacement | Contenu |
| --- | --- |
| `results/4_transformers/grid_results.csv` | macro-F1 de validation pour chaque modèle et learning rate |
| `results/4_transformers/final_runs.csv`, `transformers_summary.csv` | runs finaux par seed ; moyenne ± écart-type par modèle |
| `results/4_transformers/training_curves.csv` | pertes et macro-F1 par epoch |
| `results/4_transformers/predictions/` | probabilités val/test et seuils de chaque run final (`.npz`) |
| `results/4_transformers/all_models_comparison.csv` | **tous les modèles du projet**, moyenne ± écart-type sur le test |
| `results/4_transformers/data_info.json` | matériel, nombre moyen de jetons et part tronquée par tokenizer |
| `results/results.csv` | lignes `4_transformers` |
| `figures/4_transformers/` | `01_lr_grid` … `04_f1_per_category` |
