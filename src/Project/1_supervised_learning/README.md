# Étape 1 — Apprentissage supervisé (TF-IDF + modèles classiques)

**Question :** jusqu'où va un modèle simple, basé sur les mots, pour reconnaître les 10 catégories d'OPP-115 ? Le résultat est la référence à battre pour les étapes suivantes (CNN, BERT, LLM).

## Ordre d'exécution

Prérequis : l'étape 0 (`0_data_preparation/`) a été lancée, donc le split `data/splits/split_seed73.json` existe.

```bash
python train_supervised.py       # recherche d'hyperparamètres + évaluation + ablation (≈ 5 à 15 min)
python analysis_supervised.py    # figures et tableaux (quelques secondes)
```

Pour aller plus vite pendant le développement :

```bash
python train_supervised.py --models logreg linear_svc   # sans Random Forest (≈ 1 min)
```

## Démarche

| Étape | Ce qui est fait | Données utilisées |
| --- | --- | --- |
| Baselines Dummy | Modèles qui ne lisent pas le texte : plancher de performance | train → val, test |
| Recherche d'hyperparamètres | `GridSearchCV` + `GroupKFold` (5 folds **par politique**), métrique macro-F1. Le TF-IDF est dans le `Pipeline`, donc réappris sur chaque fold | train uniquement |
| Seuils de décision | Un seuil par catégorie, réglé sur la validation (`evaluation.py`) | validation |
| Mesure finale | Seuils de la validation appliqués au test | test, une seule fois |
| Ablation | Effet séparé de `class_weight` et du réglage des seuils (4 variantes par modèle) | val et test |

Le **meilleur modèle** est choisi sur la **validation**, jamais sur le test.

## Modèles et grilles (`models.py`)

| Modèle | Hyperparamètres explorés | Combinaisons |
| --- | --- | --- |
| TF-IDF + LogReg (One-vs-Rest) | n-grammes (1-1, 1-2), min_df (1, 2), C (0.1, 1, 10, 100), class_weight (None, balanced) | 32 |
| TF-IDF + LinearSVC (One-vs-Rest) | n-grammes, min_df, C (0.01, 0.1, 1, 10), class_weight (None, balanced) | 32 |
| TF-IDF + Random Forest (300 arbres, multi-sorties) | n-grammes, min_df, min_samples_leaf (1, 2), class_weight (None, balanced_subsample) | 16 |

Le LinearSVC ne donne pas de probabilité : son score de décision passe dans une sigmoïde pour être ramené entre 0 et 1 avant le réglage des seuils (l'ordre des segments est conservé).

## Fichiers

| Fichier | Rôle |
| --- | --- |
| `supervised_config.py` | Accès aux modules de l'étape 0, dossiers de sortie, paramètres de la validation croisée |
| `models.py` | Pipelines, grilles d'hyperparamètres, calcul des scores par catégorie |
| `train_supervised.py` | Dummy, recherche d'hyperparamètres, évaluation, ablation |
| `analysis_supervised.py` | 6 figures et 4 tableaux à partir des résultats |

## Sorties

| Emplacement | Contenu |
| --- | --- |
| `results/results.csv` | lignes `1_baseline` (Dummy + 3 modèles, val et test) et `1_ablation` |
| `results/1_supervised/cv_results/` | toutes les combinaisons testées, par modèle (scores CV et train) |
| `results/1_supervised/predictions/` | scores val/test et seuils de chaque modèle (`.npz`) |
| `results/1_supervised/models/` | LogReg et LinearSVC entraînés (`.joblib`) ; Random Forest avec `--save_rf_model` |
| `results/1_supervised/summary.json` | meilleurs hyperparamètres, scores, temps de recherche |
| `results/1_supervised/*.csv` | comparaison des modèles, ablation, top n-grammes, erreurs |
| `figures/1_supervised/` | `01_model_comparison` … `06_error_confusion` |
