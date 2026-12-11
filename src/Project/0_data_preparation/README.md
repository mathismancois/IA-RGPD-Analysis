# Étape 0 — Préparation des données, split et évaluation commune

Ce dossier prépare tout ce que les étapes suivantes réutilisent : le jeu de données nettoyé, le split train / validation / test, les figures d'analyse et la fonction d'évaluation commune.

## Ordre d'exécution

Les scripts se lancent depuis n'importe quel dossier (les chemins sont calculés dans `config.py`).

```bash
python prepare_data.py                    # 1. CSV des segments
python train_test_policies_splitting.py   # 2. split 70/10/20 par politique
python dataset_analysis.py                # 3. figures d'analyse (--show pour les afficher)
python evaluation.py                      # 4. auto-test du module d'évaluation (n'écrit rien)
python dummy_baseline_evaluation.py       # 5. baselines naïves -> premières lignes de results.csv
```

## Fichiers

| Fichier | Rôle | Produit |
| --- | --- | --- |
| `config.py` | Chemins, seed (73), 10 catégories, ratios du split. Importé par tous les scripts. | — |
| `prepare_data.py` | Relie textes et annotations d'OPP-115. | `data/opp115_usable_segments.csv` |
| `train_test_policies_splitting.py` | Split par politique, chaque catégorie présente dans chaque ensemble. Fournit `load_split()` et `get_xy()`. | `data/splits/split_seed73.json` |
| `dataset_analysis.py` | 6 figures d'analyse du dataset. | `figures/0_data_analysis/*.png`, `dataset_summary.csv` |
| `evaluation.py` | Métriques multi-label, seuils réglés sur la validation, enregistrement des résultats. | `results/results.csv` |
| `dummy_baseline_evaluation.py` | Baselines qui ne lisent pas le texte (plancher de performance). | lignes `1_baseline` dans `results.csv` |

## Utiliser le split et l'évaluation dans une autre étape

Depuis un autre dossier (par ex. `2_classic/`), ajouter ce dossier au chemin Python :

```python
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1] / "0_data_preparation"))

from train_test_policies_splitting import load_split, get_xy
from evaluation import evaluate_with_validation

train, val, test = load_split()
X_train, Y_train = get_xy(train)
X_val, Y_val = get_xy(val)
X_test, Y_test = get_xy(test)

# ... entraînement du modèle, puis probabilités P_val et P_test de forme (n, 10)

evaluate_with_validation(Y_val, P_val, Y_test, P_test,
                         model_name="tfidf_logreg", step="1_baseline",
                         params={"C": 1.0})
```

`results.csv` garde l'historique : chaque exécution **ajoute** des lignes. Pour repartir de zéro, supprimer `results/results.csv`.
