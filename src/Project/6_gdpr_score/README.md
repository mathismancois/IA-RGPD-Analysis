# Étape 6 — Score RGPD : chaque modèle sait-il noter une politique comme les juristes ?

**Question :** les étapes 1 à 5 mesurent les modèles segment par segment (macro-F1). Ici, on les teste sur l'**application finale** : donner une note RGPD sur 100 à une politique entière. Pour chacune des **23 politiques du test**, on compare le score « vrai » (annotations des juristes) au score prédit par chaque modèle.

## Ordre d'exécution

Aucun entraînement, aucun GPU : le script relit les prédictions de test déjà produites.

```bash
python run_gdpr_score.py         # quelques secondes
python analysis_gdpr_score.py    # 3 figures
```

Les modèles dont les prédictions n'existent pas encore (BERT / PrivBERT, LLM) sont ignorés, de même que le LLM tant que le dossier `5_llm_prompting/` n'est pas dans le projet : relancer les deux scripts après les runs GPU des étapes 4 et 5 les ajoute automatiquement. Un run LLM incomplet est ignoré aussi.

## Le score

| Mention RGPD (article 13) | Catégorie OPP-115 | Poids |
| --- | --- | --- |
| Finalités du traitement | First Party Collection/Use | 2 |
| Destinataires des données | Third Party Sharing/Collection | 2 |
| Durée de conservation | Data Retention | 2 |
| Droits d'accès, rectification, effacement | User Access, Edit and Deletion | 2 |
| Opposition, retrait du consentement | User Choice/Control | 2 |
| Identité et contact du responsable | Other (lien partiel) | 1 |
| Transferts hors UE | International and Specific Audiences (lien partiel) | 1 |
| Sécurité des données (bonne pratique) | Data Security | 0,5 |
| Information en cas de changement (bonne pratique) | Policy Change | 0,5 |

- **Mention couverte** : au moins **1 segment** de la politique classé dans la catégorie (`MIN_SEGMENTS` dans `gdpr_config.py`).
- **Score** = 100 × (poids des mentions couvertes) / 13.
- **Non mesurables avec OPP-115** : base légale, droit de réclamation auprès de la CNIL. **Do Not Track** est exclu (sans lien avec le RGPD).
- Le score mesure la **complétude de l'information** (la politique parle-t-elle de chaque sujet exigé ?), **pas la conformité juridique**. Les politiques d'OPP-115 datent de 2015, avant l'entrée en application du RGPD.

## La mesure

Pour chaque modèle : **écart moyen** |score prédit − score vrai| sur les 23 politiques (points sur 100), et **sens de l'écart** (moyenne signée : > 0 le modèle surnote, < 0 il sous-note). Pour les modèles à 3 seeds (CNN, BERT, PrivBERT) : un score par seed, puis moyenne ± écart-type.

Prédictions utilisées : les mêmes que dans l'évaluation commune (probabilités du test + seuils réglés sur la validation ; réponses du LLM lues avec `prompts.parse_response`, une réponse invalide = aucune catégorie).

**Repère :** « note constante » = donner à toutes les politiques du test la moyenne des scores vrais des politiques du **train**, sans lire le texte. Un modèle utile doit faire nettement mieux. (Pour le retirer : supprimer l'appel à `constant_reference` dans `run_gdpr_score.py`.)

## Fichiers

| Fichier | Rôle |
| --- | --- |
| `gdpr_config.py` | Mentions, catégories, poids, règle de couverture, emplacement des prédictions |
| `gdpr_score.py` | Couverture des mentions par politique et score sur 100 (`python gdpr_score.py` = auto-test) |
| `run_gdpr_score.py` | Score vrai, scores prédits de chaque modèle et seed, écart moyen |
| `analysis_gdpr_score.py` | 3 figures pour les diapos |

## Sorties

| Emplacement | Contenu |
| --- | --- |
| `results/6_gdpr_score/gold_scores.csv` | score vrai et mentions couvertes de chaque politique du test |
| `results/6_gdpr_score/policy_scores.csv` | score prédit et erreur, par modèle, seed et politique |
| `results/6_gdpr_score/model_ranking.csv` | écart moyen (± écart-type sur les seeds) et sens de l'écart, par modèle |
| `figures/6_gdpr_score/` | `01_gold_scores`, `02_model_ranking`, `03_pred_vs_gold` |
