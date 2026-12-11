# Projet RGPD - Classification & Analyse de Conformité

Ce projet est une suite d'outils en Python dédiée à l'analyse, au traitement, au découpage et à la classification automatique de clauses / politiques de confidentialité dans le cadre du **RGPD (GDPR)**.

---

## Authors

Mathis MANCOIS and Maxim SCHWARTZ

---

## 📁 Structure du Projet & Description des Modules

```text
Projet_RGPD_decomposed/
│
├── classifier.py
├── dummy_baseline_evaluation.py
├── modeling_and_vectorization_pipeline.py
├── prepare_data.py
├── results_interpretation.py
├── training_center_control.py
├── train_test_policies_splitting.py
│
└── utils/
    ├── constants.py
    └── csv_data_helper.py
```

---

### 1. Scripts Principaux

* **`prepare_data.py`**
  * **Fonction :** Préparation, nettoyage et normalisation des données brutes.
  * **Rôle :** Effectue le nettoyage du texte (suppression du bruit, suppression de la ponctuation/stopwords, mise en minuscules, normalisation), gère le formatage initial des datasets CSV/JSON, et prépare les variables cibles pour le pipeline ML.

* **`training_center_control.py`**
  * **Fonction :** Gestion et contrôle de l'apprentissage des modèles (entraînement centralisé).
  * **Rôle :** Orchestre l'entraînement multi-modèles, le réglage des hyperparamètres (GridSearch/RandomSearch), la validation croisée, et sauvegarde les modèles entraînés (`.pkl` / `.joblib`).

* **`classifier.py`**
  * **Fonction :** Fichier maître ou point d'entrée pour la prédiction et la classification directe de textes ou documents RGPD en utilisant des modèles pré-entraînés.
  * **Rôle :** Prend en entrée des textes non annotés et applique la chaîne de traitement (vectorisation + modèle) pour attribuer des catégories de conformité/clauses.

* **`train_test_policies_splitting.py`**
  * **Fonction :** Découpage du jeu de données au niveau document/politique (*Policy-level split*).
  * **Rôle :** Sépare les données en ensembles d'entraînement (`train`) et de test (`test`) en veillant à ce que l'intégralité d'une politique de confidentialité appartienne soit au train soit au test (évite la fuite de données inter-documents).

* **`modeling_and_vectorization_pipeline.py`**
  * **Fonction :** Construction et exécution de la chaîne d'extraction de caractéristiques et de modélisation.
  * **Rôle :** Transforme le texte préparé en vecteurs numériques (ex. TF-IDF, Embeddings) et configure les pipelines scikit-learn / modèles de classification (ex. SVM, Random Forest, Logistic Regression).

* **`dummy_baseline_evaluation.py`**
  * **Fonction :** Évaluation des performances par rapport à un modèle baseline naïf.
  * **Rôle :** Entraîne des classifieurs basiques (ex. `DummyClassifier` prédisant la classe majoritaire ou de manière aléatoire) afin de fixer un seuil minimal de performance (*baseline*) et comparer la valeur ajoutée des modèles complexes.

* **`results_interpretation.py`**
  * **Fonction :** Analyse approfondie et restitution des résultats.
  * **Rôle :** Génère des métriques détaillées (Matrice de confusion, Precision, Recall, F1-score), des graphiques de performance et permet l'explicabilité du modèle (ex. extraction des termes les plus discriminants par catégorie).

---

### 2. Dossier Utility (`utils/`)

* **`utils/constants.py`**
  * **Fonction :** Définition centralisée des constantes du projet.
  * **Rôle :** Contient les chemins d'accès aux fichiers (data, outputs, models), les listes de labels/catégories RGPD, les paramètres par défaut et les constantes de configuration.

* **`utils/csv_data_helper.py`**
  * **Fonction :** Module d'assistance pour le chargement et la sauvegarde des fichiers CSV.
  * **Rôle :** Fournit des fonctions réutilisables pour lire proprement les CSV, vérifier les colonnes requises, gérer les encodages (`utf-8`) et sauvegarder les prédictions ou données transformées.

---

## 🛠️ How to use it ?

Cette section décrit le workflow d'exécution recommandé et les options d'interfaçage en ligne de commande.

### Workflow d'utilisation standard

1. **Préparation des données :**
   ```bash
   python prepare_data.py --input raw_data.csv --output cleaned_data.csv
   ```

2. **Séparation Train / Test :**
   ```bash
   python train_test_policies_splitting.py --data cleaned_data.csv --split-ratio 0.8 --output-dir data/
   ```

3. **Évaluation de la Baseline (optionnel) :**
   ```bash
   python dummy_baseline_evaluation.py --train data/train.csv --test data/test.csv
   ```

4. **Entraînement des modèles :**
   ```bash
   python training_center_control.py --train data/train.csv --model-type rf --save-model models/best_rf.joblib
   ```

5. **Interprétation des résultats :**
   ```bash
   python results_interpretation.py --model models/best_rf.joblib --test data/test.csv --report-dir reports/
   ```

6. **Inférence / Classification sur nouveau texte :**
   ```bash
   python classifier.py --model models/best_rf.joblib --input new_policy.txt
   ```

---

### Options en Ligne de Commande (CLI)

#### `prepare_data.py`
| Option / Argument | Description | Valeur par défaut |
| :--- | :--- | :--- |
| `--input`, `-i` | Chemin vers le fichier CSV de données brutes. | *Requis* |
| `--output`, `-o` | Chemin de sortie du CSV nettoyé. | `data/cleaned_data.csv` |
| `--language`, `-l` | Langue du texte pour les stopwords (`fr`, `en`). | `fr` |

#### `train_test_policies_splitting.py`
| Option / Argument | Description | Valeur par défaut |
| :--- | :--- | :--- |
| `--data`, `-d` | Fichier CSV contenant les données nettoyées. | *Requis* |
| `--split-ratio`, `-r` | Proportion du dataset dédiée à l'entraînement (ex. `0.8` pour 80%). | `0.8` |
| `--seed`, `-s` | Graine aléatoire (*Random state*) pour la reproductibilité. | `42` |
| `--output-dir` | Dossier de destination pour `train.csv` et `test.csv`. | `data/split/` |

#### `training_center_control.py`
| Option / Argument | Description | Valeur par défaut |
| :--- | :--- | :--- |
| `--train` | Fichier CSV d'entraînement. | `data/split/train.csv` |
| `--model-type`, `-m` | Algorithme à utiliser (`rf`=RandomForest, `svm`=SVM, `logreg`=Logistic Regression). | `svm` |
| `--grid-search` | Active la recherche d'hyperparamètres (*Flag*). | `False` |
| `--save-model` | Chemin où sauvegarder le modèle entraîné. | `models/model.joblib` |

#### `classifier.py`
| Option / Argument | Description | Valeur par défaut |
| :--- | :--- | :--- |
| `--model`, `-m` | Chemin vers le modèle pré-entraîné (`.joblib` ou `.pkl`). | `models/model.joblib` |
| `--input`, `-i` | Fichier texte ou CSV à classifier. | *Requis* |
| `--output`, `-o` | Fichier de destination contenant les prédictions. | `predictions.csv` |




*README généré par IA (Gemini)*