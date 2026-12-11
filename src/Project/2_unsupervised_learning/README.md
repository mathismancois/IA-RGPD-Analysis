# Étape 2 — Apprentissage non supervisé (thèmes NMF et clusters KMeans)

**Question :** les catégories définies par les juristes se retrouvent-elles dans le texte **sans aucune étiquette** ? Et les regroupements trouvés aident-ils un classifieur ?

## Ordre d'exécution

Prérequis : étape 0 (split) et étape 1 (`train_supervised.py`, pour la référence TF-IDF + LogReg et ses hyperparamètres).

```bash
python run_unsupervised.py        # balayage de k, analyse k=10, t-SNE, thèmes comme features (≈ 20 s)
python analysis_unsupervised.py   # figures (quelques secondes)
```

## Démarche

| Étape | Ce qui est fait | Données |
| --- | --- | --- |
| Représentation | TF-IDF sans mots outils (`stop_words="english"`, `min_df=5`, `max_df=0.5`) pour des thèmes lisibles | train |
| NMF (thèmes) | Chaque segment = mélange de k thèmes ; thème dominant = plus grand poids | appris sur le train, appliqué au test |
| LSA + KMeans (clusters) | SVD à 100 dimensions + normalisation, puis KMeans : chaque segment dans un seul cluster | appris sur le train, appliqué au test |
| Choix de k | k = 5 à 20 : cohérence NPMI (NMF), silhouette (KMeans), ARI / NMI face aux catégories | train et test |
| Analyse à k = 10 | Mots-clés, matrice groupe × catégorie, catégorie la plus proche de chaque groupe | train |
| t-SNE | Carte 2D des segments du train (vecteurs LSA), en petits multiples par catégorie et par cluster | train |
| Thèmes comme features | LogReg sur les proportions de thèmes (seules, ou ajoutées au TF-IDF de l'étape 1) | protocole commun : seuils sur val, mesure sur test |

**Les catégories annotées ne servent jamais à apprendre** les thèmes ou les clusters : elles ne sont utilisées qu'après coup, pour mesurer l'accord.

### Mesures

| Mesure | Ce qu'elle dit | Étiquettes ? |
| --- | --- | --- |
| Cohérence NPMI | Les mots principaux d'un thème apparaissent-ils ensemble dans les segments ? (−1 à 1) | non |
| Silhouette | Les clusters sont-ils compacts et séparés ? (−1 à 1, souvent proche de 0 sur du texte) | non |
| ARI | Accord entre groupes et catégories, corrigé du hasard (0 = hasard, 1 = identique) | oui |
| NMI | Information commune entre groupes et catégories (0 à 1) | oui |

ARI et NMI comparent des partitions (un groupe par segment) : ils sont calculés sur les segments à **une seule catégorie** (≈ 50 %). La matrice groupe × catégorie utilise tous les segments.

## Fichiers

| Fichier | Rôle |
| --- | --- |
| `unsupervised_config.py` | Accès aux modules de l'étape 0, dossiers de sortie, paramètres (k, TF-IDF, SVD) |
| `unsupervised_models.py` | TF-IDF, NMF, LSA + KMeans, NPMI, silhouette, ARI / NMI, mots-clés, table groupe × catégorie |
| `run_unsupervised.py` | Enchaîne toutes les expériences et écrit les résultats |
| `analysis_unsupervised.py` | 6 figures à partir des résultats |

## Sorties

| Emplacement | Contenu |
| --- | --- |
| `results/2_unsupervised/k_selection.csv` | métriques pour chaque k et chaque méthode |
| `results/2_unsupervised/nmf_topics.csv`, `kmeans_clusters.csv` | groupes à k = 10 : mots-clés, taille, part de chaque catégorie, catégorie la plus proche |
| `results/2_unsupervised/agreement_k10.csv` | ARI / NMI à k = 10, train et test |
| `results/2_unsupervised/train_assignments.csv` | thème, cluster et coordonnées t-SNE de chaque segment du train |
| `results/2_unsupervised/topic_features.csv` | macro-F1 des LogReg avec thèmes comme features |
| `results/results.csv` | lignes `2_topic_features` (val et test) |
| `figures/2_unsupervised/` | `01_k_selection` … `06_topic_features` |
