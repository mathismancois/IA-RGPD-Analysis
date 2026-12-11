"""
train_test_policies_splitting.py — Étape 0.2 : split train / validation / test
===============================================================================

Rôle
----
Découper le jeu de données en trois ensembles, au niveau des POLITIQUES :
    - train (70 %)      : pour entraîner les modèles ;
    - validation (10 %) : pour tous les réglages (hyperparamètres, seuils,
                          early stopping, choix du prompt) ;
    - test (20 %)       : pour le chiffre final de chaque modèle, utilisé une seule fois.

Pourquoi par politique et pas par segment ?
    Les segments d'une même politique se ressemblent (même site, même rédacteur,
    mêmes formules). Si une politique avait des segments en train ET en test,
    le modèle reconnaîtrait le style du site au lieu d'apprendre les catégories :
    les scores seraient gonflés. Ici, une politique entière va dans un seul ensemble.

Conséquence : 70/10/20 porte sur les 115 politiques (-> 80 / 12 / 23). Les
politiques n'ayant pas la même taille, la part des SEGMENTS s'en écarte un peu
(66.7 % / 9.6 % / 23.7 % avec la seed 73).

Le split est sauvegardé dans data/splits/split_seed<SEED>.json. Toutes les
étapes (piste classique et piste deep) le rechargent avec load_split() :
elles travaillent donc exactement sur le même découpage.

Déroulé
-------
    Étape 1 : charger le CSV et construire les étiquettes multi-label
    Étape 2 : découper les politiques en train / val / test
    Étape 3 : vérifier que chaque catégorie est présente dans chaque ensemble
    Étape 4 : sauvegarder le split et pouvoir le recharger
    Étape 5 : résumé du split (politiques, segments, catégories par ensemble)

Utilisation
-----------
En ligne de commande (une fois, après prepare_data.py) :
    python train_test_policies_splitting.py            # crée et sauvegarde le split
    python train_test_policies_splitting.py --seed 12  # autre seed

Dans une autre étape du projet :
    from train_test_policies_splitting import load_split, get_xy
    train, val, test = load_split()
    X_train, Y_train = get_xy(train)    # textes + matrice multi-label (n_segments x 10)

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""

# =============================================================================
# IMPORTS
# =============================================================================
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from config import CATEGORIES, LABEL_SEP, SEED, SEGMENTS_CSV, SPLIT_DIR, SPLIT_RATIOS

SPLITS = ("train", "val", "test")   # ordre des ensembles partout dans le projet


# =============================================================================
# ÉTAPE 1 — Charger le CSV et construire les étiquettes multi-label
# =============================================================================
def load_segments(path=SEGMENTS_CSV) -> pd.DataFrame:
    """
    Charge le CSV produit par prepare_data.py.

    Ajoute la colonne label_list : la colonne "labels" ("A|B") transformée en
    liste Python (["A", "B"]), plus pratique à manipuler.
    keep_default_na=False : un labels vide reste "" (et non NaN).

    Args:
        path: chemin du CSV des segments.

    Returns:
        pd.DataFrame: colonnes policy, segment_id, text, labels, label_list.
    """
    df = pd.read_csv(path, encoding="utf-8", keep_default_na=False)
    df["label_list"] = df["labels"].apply(lambda s: s.split(LABEL_SEP) if s else [])
    return df


def label_matrix(df: pd.DataFrame) -> np.ndarray:
    """
    Construit la matrice multi-label Y.

    Y[i, k] = 1 si le segment i contient la catégorie CATEGORIES[k], sinon 0.
    L'ordre des colonnes est celui de config.CATEGORIES, le même partout.

    Exemple : un segment "Data Retention|First Party Collection/Use" donne
              [1, 0, 0, 0, 1, 0, 0, 0, 0, 0].

    Args:
        df: DataFrame avec la colonne label_list.

    Returns:
        np.ndarray: matrice 0/1 de forme (n_segments, 10).
    """
    return np.array([[int(cat in labels) for cat in CATEGORIES] for labels in df["label_list"]])


def get_xy(df: pd.DataFrame):
    """
    Renvoie les entrées et les sorties d'un ensemble, prêtes pour un modèle.

    Args:
        df: un des ensembles renvoyés par load_split().

    Returns:
        tuple: (X, Y) avec X la série des textes et Y la matrice multi-label (n, 10).
    """
    return df["text"], label_matrix(df)


def binary_target(df: pd.DataFrame, target: str = "First Party Collection/Use") -> np.ndarray:
    """
    Étiquette binaire pour UNE catégorie (reprend l'ancien cas binaire du Lab 2).

    Args:
        df: DataFrame avec la colonne label_list.
        target: catégorie cible.

    Returns:
        np.ndarray: vecteur 0/1 de forme (n_segments,).
    """
    return df["label_list"].apply(lambda labels: int(target in labels)).to_numpy()


# =============================================================================
# ÉTAPE 2 — Découper les politiques en train / validation / test
# =============================================================================
def _split_policies(policies: np.ndarray, seed: int) -> dict:
    """
    Découpe une liste de politiques en trois groupes, en deux temps.

    GroupShuffleSplit ne sait faire que deux groupes à la fois, donc :
        2a. on sépare d'abord le TEST (20 % des politiques) du reste (80 %) ;
        2b. dans ce reste, on sépare la VALIDATION du TRAIN.
            10 % du total = 0.1 / 0.8 = 12.5 % du reste.

    Ici chaque « échantillon » est une politique et son groupe est elle-même :
    on mélange donc simplement les politiques avec la seed donnée.

    Args:
        policies: noms des politiques, triés (l'ordre de départ doit être fixe
            pour que la seed donne toujours le même résultat).
        seed: graine du tirage aléatoire.

    Returns:
        dict: {"train": [...], "val": [...], "test": [...]}, listes de noms triées.
    """
    ratios = SPLIT_RATIOS
    idx = np.arange(len(policies))

    # 2a. Test contre (train + validation)
    gss_test = GroupShuffleSplit(n_splits=1, test_size=ratios["test"], random_state=seed)
    trainval_idx, test_idx = next(gss_test.split(idx, groups=policies))

    # 2b. Validation contre train, dans ce qui reste
    val_share = ratios["val"] / (ratios["train"] + ratios["val"])
    gss_val = GroupShuffleSplit(n_splits=1, test_size=val_share, random_state=seed)
    train_idx, val_idx = next(gss_val.split(trainval_idx, groups=policies[trainval_idx]))

    return {
        "train": sorted(policies[trainval_idx[train_idx]].tolist()),
        "val": sorted(policies[trainval_idx[val_idx]].tolist()),
        "test": sorted(policies[test_idx].tolist()),
    }


# =============================================================================
# ÉTAPE 3 — Vérifier que chaque catégorie est présente dans chaque ensemble
# =============================================================================
def _missing_categories(df: pd.DataFrame, split_policies: dict, min_segments: int) -> dict:
    """
    Liste les catégories trop rares dans un des ensembles.

    Certaines catégories sont rares (Do Not Track : 32 segments sur 3 792).
    Un tirage malchanceux pourrait n'en mettre aucune dans la validation : on ne
    pourrait alors ni régler son seuil ni mesurer sa F1.

    Args:
        df: segments (avec label_list).
        split_policies: découpage renvoyé par _split_policies().
        min_segments: nombre minimal de segments exigé par catégorie et par ensemble.

    Returns:
        dict: {ensemble: [catégories sous le minimum]} ; vide si tout va bien.
    """
    missing = {}
    for name in SPLITS:
        part = df[df["policy"].isin(split_policies[name])]
        counts = label_matrix(part).sum(axis=0)
        low = [cat for cat, n in zip(CATEGORIES, counts) if n < min_segments]
        if low:
            missing[name] = low
    return missing


def make_split(df: pd.DataFrame, seed: int = SEED, min_segments: int = 3, max_tries: int = 100) -> dict:
    """
    Construit le split en garantissant la présence de toutes les catégories.

    Étapes :
        1. On découpe les politiques avec la seed demandée (étape 2).
        2. On vérifie la présence de chaque catégorie (étape 3).
        3. Si une catégorie a moins de min_segments segments dans un ensemble,
           on recommence avec seed+1, seed+2, ... (déterministe : même résultat
           à chaque exécution). La seed réellement utilisée est enregistrée.

    Args:
        df: segments (sortie de load_segments()).
        seed: seed demandée.
        min_segments: minimum de segments par catégorie et par ensemble.
        max_tries: nombre maximal de seeds essayées.

    Returns:
        dict: seed utilisée, seed demandée, ratios, minimum exigé et les trois
        listes de politiques.

    Raises:
        RuntimeError: si aucune seed ne satisfait la contrainte.
    """
    policies = np.array(sorted(df["policy"].unique()))   # ordre fixe -> résultat reproductible

    for attempt in range(max_tries):
        current_seed = seed + attempt
        split_policies = _split_policies(policies, current_seed)            # étape 2
        if not _missing_categories(df, split_policies, min_segments):       # étape 3
            if attempt:
                print(f"[!] Seed {seed} rejetée (catégorie trop rare dans un ensemble). "
                      f"Seed retenue : {current_seed}")
            return {"seed": current_seed, "requested_seed": seed, "ratios": SPLIT_RATIOS,
                    "min_segments_per_category": min_segments, **split_policies}

    raise RuntimeError(f"Aucune seed entre {seed} et {seed + max_tries - 1} ne couvre toutes les "
                       f"catégories avec au moins {min_segments} segments par ensemble.")


# =============================================================================
# ÉTAPE 4 — Sauvegarder le split et le recharger
# =============================================================================
def split_path(seed: int = SEED):
    """Chemin du fichier JSON du split pour une seed donnée."""
    return SPLIT_DIR / f"split_seed{seed}.json"


def save_split(split: dict, path=None):
    """
    Écrit le split en JSON (lisible, versionnable avec git).

    Le fichier est nommé d'après la seed DEMANDÉE : load_split(seed) le retrouve
    même si une seed suivante a été retenue à l'étape 3.

    Args:
        split: dictionnaire renvoyé par make_split().
        path: chemin de sortie (par défaut data/splits/split_seed<seed>.json).

    Returns:
        Path: chemin du fichier écrit.
    """
    path = path or split_path(split["requested_seed"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_split(seed: int = SEED, segments_csv=SEGMENTS_CSV):
    """
    Recharge le split sauvegardé : c'est LA fonction à utiliser dans les étapes 1 à 7.

    Args:
        seed: seed du split à recharger.
        segments_csv: chemin du CSV des segments.

    Returns:
        tuple: (train, val, test), trois DataFrames de segments.

    Raises:
        FileNotFoundError: si le split n'a pas encore été créé.
    """
    path = split_path(seed)
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable : lancer d'abord train_test_policies_splitting.py")

    split = json.loads(path.read_text(encoding="utf-8"))
    df = load_segments(segments_csv)
    return tuple(df[df["policy"].isin(split[name])].reset_index(drop=True) for name in SPLITS)


# =============================================================================
# ÉTAPE 5 — Résumé du split
# =============================================================================
def describe_split(df: pd.DataFrame, split: dict) -> pd.DataFrame:
    """
    Compte politiques, segments et segments par catégorie dans chaque ensemble.

    Args:
        df: tous les segments.
        split: dictionnaire du split (listes de politiques).

    Returns:
        pd.DataFrame: une colonne par ensemble (train, val, test), une ligne par compteur.
    """
    rows = {}
    for name in SPLITS:
        part = df[df["policy"].isin(split[name])]
        rows[name] = {"policies": part["policy"].nunique(), "segments": len(part),
                      **dict(zip(CATEGORIES, label_matrix(part).sum(axis=0)))}
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split 70/10/20 par politique (Grp 9).")
    parser.add_argument("--seed", 
                        type=int, 
                        default=SEED, 
                        help=f"Seed du découpage. Défaut : {SEED}")
    parser.add_argument("--min_segments", 
                        type=int, 
                        default=3,
                        help="Nombre minimal de segments par catégorie dans chaque ensemble. Défaut : 3")
    args = parser.parse_args()

    df = load_segments()                                   # Étape 1
    split = make_split(df, args.seed, args.min_segments)   # Étapes 2 et 3
    path = save_split(split)                               # Étape 4

    summary = describe_split(df, split)                    # Étape 5
    total = summary.loc["segments"].sum()
    print(f"Split sauvegardé dans {path} (seed {split['seed']})\n")
    print(summary.to_string())
    print("\nPart des segments : " + ", ".join(
        f"{name} {summary.loc['segments', name] / total:.1%}" for name in SPLITS))
