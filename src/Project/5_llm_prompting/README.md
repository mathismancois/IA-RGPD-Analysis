# Étape 5 — LLM sans entraînement (zero-shot et few-shot)

**Question :** faut-il encore annoter des données et entraîner un modèle ? Un LLM généraliste, à qui on décrit la tâche (zero-shot) ou à qui on montre quelques exemples (few-shot), fait-il aussi bien que les modèles entraînés sur 2 529 segments ?

## Installation

```bash
pip install transformers accelerate bitsandbytes
python -c "import torch; print(torch.cuda.is_available())"
```

Le modèle **Qwen3-8B** (`Qwen/Qwen3-8B`) est téléchargé automatiquement depuis HuggingFace au premier lancement (≈ 16 Go sur disque). Quantifié en 4 bits, il occupe ≈ 5-6 Go de VRAM.

## Ordre d'exécution

Prérequis : étape 0 (split). Les étapes 1 à 4 sont nécessaires pour que la comparaison finale soit complète (les modèles absents sont omis).

```bash
python run_llm.py --dry_run        # construit les prompts dans results/5_llm/prompts/ (sans GPU) : à relire
python run_llm.py --limit 20       # essai sur 20 segments (≈ 1 min, rien n'est enregistré dans results.csv)
python run_llm.py                  # les 5 configurations, validation puis test (≈ 1 à 2 h sur GPU)
python analysis_llm.py             # figures et comparaison finale de tous les modèles
```

Le run est **reprenable** : chaque réponse est écrite dès qu'elle est générée (`results/5_llm/responses/`). Après une interruption, relancer la même commande reprend là où elle s'était arrêtée.

Options : `--configs zs_definitions fs_k3`, `--splits val`, `--model_id <autre LLM>`, `--quantization 8bit`.
**Mémoire GPU insuffisante :** baisser `TOKENS_PER_BATCH` dans `llm_config.py` (le script coupe aussi automatiquement les lots en deux en cas d'erreur de mémoire).

## Démarche

| Configuration | Consigne | Exemples dans le prompt | Longueur du prompt |
| --- | --- | --- | --- |
| `zs_names` | noms des 10 catégories | aucun | ≈ 100 mots |
| `zs_definitions` | noms + définition courte (schéma OPP-115) | aucun | ≈ 220 mots |
| `fs_k1` | noms + définitions | 1 par catégorie (10) | ≈ 700 mots |
| `fs_k3` | noms + définitions | 3 par catégorie (30) | ≈ 1 900 mots |
| `fs_k5` | noms + définitions | 5 par catégorie (50) | ≈ 2 900 mots |

- **Format de réponse demandé :** une liste JSON des noms exacts des catégories. Une réponse sans liste lisible, ou avec une catégorie inventée, est **invalide** : elle compte comme « aucune catégorie », donc comme une erreur, et son taux est rapporté.
- **Exemples few-shot :** segments courts (≤ 80 mots) du **train**, de préférence à une seule catégorie, tirés avec une seed fixe ; les mêmes pour tous les segments.
- **Génération :** déterministe (`do_sample=False`), 64 jetons max, mode « réflexion » de Qwen3 désactivé.
- **Évaluation :** le LLM répond directement oui / non par catégorie, sans probabilités, donc **pas de seuils** : `evaluate()` de `evaluation.py`. La **validation** sert à choisir la configuration retenue ; le **test** (898 segments) donne le chiffre comparable à tous les autres modèles.

## Fichiers

| Fichier | Rôle |
| --- | --- |
| `llm_config.py` | Modèle, quantification, configurations comparées, génération, chemins |
| `prompts.py` | Définitions des catégories, consigne, exemples few-shot, lecture des réponses (`python prompts.py` = auto-test) |
| `run_llm.py` | Chargement 4 bits, génération par lots adaptatifs avec reprise, évaluation |
| `analysis_llm.py` | 4 figures, comparaison finale de tous les modèles, exemples d'erreurs |

## Sorties

| Emplacement | Contenu |
| --- | --- |
| `results/5_llm/prompts/` | un prompt complet par configuration (lisible, pour la présentation) |
| `results/5_llm/responses/` | réponses brutes du LLM, une ligne JSON par segment |
| `results/5_llm/llm_summary.csv` | macro/micro-F1, taux de réponses invalides, secondes par segment |
| `results/5_llm/final_comparison.csv` | **tous les modèles du projet**, moyenne ± écart-type sur le test |
| `results/5_llm/llm_errors_examples.csv` | erreurs du LLM retenu, avec le segment et la réponse brute |
| `results/results.csv` | lignes `5_llm` |
| `figures/5_llm/` | `01_prompt_and_k` … `04_final_comparison` |
