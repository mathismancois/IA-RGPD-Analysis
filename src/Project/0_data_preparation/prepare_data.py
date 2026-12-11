"""
prepare_data.py — Étape 0.1 : préparation des données OPP-115
==============================================================

Rôle
----
OPP-115 fournit les données en deux morceaux séparés :
    - les TEXTES des 115 politiques (sanitized_policies/*.html), découpés en
      segments (≈ paragraphes) séparés par "|||" ;
    - les ANNOTATIONS des juristes (consolidation/threshold-X/*.csv), où chaque
      ligne dit « le segment n° k de la politique P contient la catégorie C ».

Ce script relie les deux et produit UN SEUL fichier, utilisé par toutes les
étapes suivantes :

    data/opp115_usable_segments.csv
    colonnes : policy | segment_id | text | labels

    - policy     : nom de la politique (ex. "105_amazon.com")
    - segment_id : numéro du segment dans la politique (0, 1, 2, ...)
    - text       : texte du segment, nettoyé des balises HTML
    - labels     : catégories du segment séparées par "|"
                   (ex. "Data Retention|First Party Collection/Use"),
                   vide si le segment n'a aucune annotation

Déroulé
-------
    Étape 1 : lire les segments de texte (une ligne par segment)
    Étape 2 : lire les annotations (une ligne par annotation)
    Étape 3 : regrouper les annotations -> une liste de catégories par segment
    Étape 4 : joindre texte et catégories sur (politique, numéro de segment)
    Étape 5 : écrire le CSV

Utilisation
-----------
    python prepare_data.py                  # seuil d'accord 0.5 (défaut)
    python prepare_data.py --threshold 0.75 # annotations plus sûres, mais moins nombreuses

À relancer seulement si on change le seuil de consolidation.

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""

# =============================================================================
# IMPORTS
# =============================================================================
import argparse
import re

import pandas as pd

from config import (CONSOLIDATION_DIR, CONSOLIDATION_THRESHOLD, LABEL_SEP,
                    POLICIES_DIR, SEGMENTS_CSV)


def clean_text(text: str) -> str:
    """
    Nettoyage léger d'un segment.

    On enlève seulement ce qui n'est pas du texte (balises HTML, espaces en trop).
    On NE retire PAS la ponctuation, les majuscules ou les mots outils : chaque
    modèle fera son propre prétraitement (TF-IDF, tokenizer BERT...), et un BERT
    a besoin du texte le plus proche possible de l'original.

    Args:
        text: texte brut du segment, avec éventuellement des balises HTML.

    Returns:
        str: texte sans balises, espaces multiples réduits à un seul.
    """
    text = re.sub(r"<[^>]+>", " ", text)   # "<p>Bonjour</p>" -> " Bonjour "
    text = re.sub(r"\s+", " ", text)       # espaces, tabulations, retours à la ligne -> un espace
    return text.strip()


# =============================================================================
# ÉTAPE 1 — Lire les segments de texte : une ligne par segment
# =============================================================================
def read_segments(policies_dir=POLICIES_DIR) -> pd.DataFrame:
    """
    Lit toutes les politiques et les découpe en segments.

    Chaque fichier .html contient une politique entière ; ses segments sont
    séparés par la chaîne "|||". Le numéro d'un segment est sa position dans
    le fichier (0 pour le premier) : c'est ce numéro que les annotations utilisent.

    Args:
        policies_dir: dossier sanitized_policies/ d'OPP-115.

    Returns:
        pd.DataFrame: colonnes policy, segment_id, text (une ligne par segment).

    Raises:
        FileNotFoundError: si le dossier ne contient aucun fichier .html.
    """
    rows = []
    for path in sorted(policies_dir.glob("*.html")):
        policy = path.stem                                  # "105_amazon.com.html" -> "105_amazon.com"
        segments = path.read_text(encoding="utf-8").split("|||")
        for seg_id, text in enumerate(segments):
            rows.append({"policy": policy, "segment_id": seg_id, "text": clean_text(text)})

    if not rows:
        raise FileNotFoundError(f"Aucun fichier .html trouvé dans {policies_dir}")

    segments_df = pd.DataFrame(rows)
    print(f"[1] {len(segments_df)} segments lus dans {segments_df['policy'].nunique()} politiques")
    return segments_df


# =============================================================================
# ÉTAPE 2 — Lire les annotations : une ligne par annotation
# =============================================================================
def read_annotations(annot_dir) -> pd.DataFrame:
    """
    Lit les annotations consolidées de toutes les politiques.

    Les fichiers CSV d'OPP-115 n'ont pas d'en-tête. Seules deux colonnes nous servent :
        colonne 4 : numéro du segment annoté
        colonne 5 : catégorie de pratique (ex. "First Party Collection/Use")
    Un même segment peut apparaître plusieurs fois (plusieurs pratiques, ou la même
    catégorie annotée plusieurs fois) : on dédoublonne à l'étape 3.

    Args:
        annot_dir: dossier consolidation/threshold-X-overlap-similarity/.

    Returns:
        pd.DataFrame: colonnes segment_id, category, policy (une ligne par annotation).

    Raises:
        FileNotFoundError: si le dossier ne contient aucun fichier .csv.
    """
    annots = []
    for path in sorted(annot_dir.glob("*.csv")):
        df_a = pd.read_csv(path, header=None, usecols=[4, 5], names=["segment_id", "category"])
        df_a["policy"] = path.stem          # même nom de politique que le fichier .html
        annots.append(df_a)

    if not annots:
        raise FileNotFoundError(f"Aucun fichier d'annotations .csv trouvé dans {annot_dir}")

    annots_df = pd.concat(annots, ignore_index=True)
    print(f"[2] {len(annots_df)} annotations lues dans {annots_df['policy'].nunique()} fichiers")
    return annots_df


# =============================================================================
# ÉTAPES 3 et 4 — Une liste de catégories par segment, puis jointure avec le texte
# =============================================================================
def build_dataset(segments_df: pd.DataFrame, annots_df: pd.DataFrame) -> pd.DataFrame:
    """
    Associe à chaque segment la liste de ses catégories.

    Étape 3 : pour chaque (politique, segment), on rassemble les catégories
              annotées, sans doublon et triées, séparées par "|".
    Étape 4 : jointure « left » avec les textes : on garde TOUS les segments,
              même ceux sans annotation (labels = "").
              Puis on retire les segments vides (texte de longueur 0).

    Args:
        segments_df: sortie de read_segments().
        annots_df: sortie de read_annotations().

    Returns:
        pd.DataFrame: colonnes policy, segment_id, text, labels.
    """
    # --- Étape 3 : regroupement des catégories par segment -------------------
    labels = (
        annots_df.groupby(["policy", "segment_id"])["category"]
        .apply(lambda cats: LABEL_SEP.join(sorted(set(cats))))   # set() enlève les doublons
        .reset_index(name="labels")
    )

    # --- Étape 4 : jointure texte + catégories --------------------------------
    df = segments_df.merge(labels, on=["policy", "segment_id"], how="left")
    df["labels"] = df["labels"].fillna("")          # segment sans annotation -> chaîne vide

    # Contrôle : chaque annotation doit pointer vers un segment qui existe.
    # Si ce n'est pas le cas, les noms de fichiers ou la numérotation ne correspondent pas.
    orphans = labels.merge(segments_df, on=["policy", "segment_id"], how="left")["text"].isna().sum()
    if orphans:
        print(f"[!] {orphans} segments annotés introuvables dans les textes (noms de fichiers ?)")

    # On retire les segments vides (ex. un "|||" en fin de fichier)
    return df[df["text"].str.len() > 0].reset_index(drop=True)


# =============================================================================
# ÉTAPE 5 — Enchaînement complet et écriture du CSV
# =============================================================================
def main(threshold: str = CONSOLIDATION_THRESHOLD, output_csv=SEGMENTS_CSV) -> pd.DataFrame:
    """
    Enchaîne les étapes 1 à 4 et écrit le CSV final.

    Args:
        threshold: seuil de consolidation des annotations ("0.5", "0.75" ou "1.0").
        output_csv: chemin du CSV à écrire.

    Returns:
        pd.DataFrame: le jeu de données écrit.
    """
    annot_dir = CONSOLIDATION_DIR / f"threshold-{threshold}-overlap-similarity"

    segments_df = read_segments()                  # Étape 1
    annots_df = read_annotations(annot_dir)        # Étape 2
    df = build_dataset(segments_df, annots_df)     # Étapes 3 et 4

    df.to_csv(output_csv, index=False, encoding="utf-8")   # Étape 5
    print(f"[5] {len(df)} segments écrits dans {output_csv}")
    print(f"    Segments sans annotation : {(df['labels'] == '').sum()}")
    print(df.head())
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Préparation des données OPP-115 (Grp 9).")
    parser.add_argument(
        "--threshold",
        default=CONSOLIDATION_THRESHOLD,
        choices=["0.5", "0.75", "1.0"],
        help=f"Seuil de consolidation des annotations. Défaut : {CONSOLIDATION_THRESHOLD}",
    )
    args = parser.parse_args()
    main(args.threshold)
