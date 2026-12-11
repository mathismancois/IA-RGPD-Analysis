"""
Projet Intro to AI — OPP-115
Script 1 : préparation des données

Lit les segments de texte (sanitized_policies) et les annotations consolidées,
les relie par (politique, numéro de segment), et écrit un seul CSV prêt à l'emploi :

    policy | segment_id | text | labels

- text   : texte du segment, nettoyé des balises HTML
- labels : catégories du segment séparées par "|"
           (ex. "Data Retention|First Party Collection/Use")
           vide si le segment n'a aucune annotation

À lancer une seule fois (ou à chaque changement de seuil de consolidation).
"""

# ---------------------------------------------------------------------------
# IMPORTS
# ---------------------------------------------------------------------------
import glob
import os
import re
import pandas as pd

# ---------------------------------------------------------------------------
# Paramètres
# ---------------------------------------------------------------------------
DATA_DIR = "../../data/"  # à adapter
POLICIES_DIR = os.path.join(DATA_DIR, "sanitized_policies")
ANNOT_DIR = os.path.join(DATA_DIR, "consolidation", "threshold-0.5-overlap-similarity")
OUTPUT_CSV = os.path.join(DATA_DIR, "opp115_usable_segments.csv")
LABEL_SEP = "|"  # séparateur des catégories


def clean_text(text: str) -> str:
    """Nettoyage léger : enlève les balises HTML et les espaces multiples."""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ---------------------------------------------------------------------------
# 1. Segments de texte : une ligne par segment
# ---------------------------------------------------------------------------
rows = []
for path in sorted(glob.glob(os.path.join(POLICIES_DIR, "*.html"))):
    policy = os.path.splitext(os.path.basename(path))[0]
    with open(path, encoding="utf-8") as f:
        segments = f.read().split("|||")
    for seg_id, text in enumerate(segments):
        rows.append({"policy": policy, "segment_id": seg_id, "text": clean_text(text)})

segments_df = pd.DataFrame(rows)
print(f"[1] {len(segments_df)} segments lus dans {segments_df['policy'].nunique()} politiques")

# ---------------------------------------------------------------------------
# 2. Annotations : colonne 4 = numéro de segment, colonne 5 = catégorie
# ---------------------------------------------------------------------------
annots = []
for path in sorted(glob.glob(os.path.join(ANNOT_DIR, "*.csv"))):
    policy = os.path.splitext(os.path.basename(path))[0]
    df_a = pd.read_csv(path, header=None, usecols=[4, 5], names=["segment_id", "category"])
    df_a["policy"] = policy
    annots.append(df_a)

annots_df = pd.concat(annots, ignore_index=True)
print(f"[2] {len(annots_df)} annotations lues dans {annots_df['policy'].nunique()} fichiers")

# ---------------------------------------------------------------------------
# 3. Une liste de catégories (sans doublon, triée) par segment
# ---------------------------------------------------------------------------
labels = (
    annots_df.groupby(["policy", "segment_id"])["category"]
    .apply(lambda cats: LABEL_SEP.join(sorted(set(cats))))
    .reset_index(name="labels")
)

# ---------------------------------------------------------------------------
# 4. Jointure texte + étiquettes sur (politique, numéro de segment)
# ---------------------------------------------------------------------------
df = segments_df.merge(labels, on=["policy", "segment_id"], how="left")
df["labels"] = df["labels"].fillna("")

# Vérification : toute annotation doit correspondre à un segment existant
orphans = labels.merge(segments_df, on=["policy", "segment_id"], how="left")["text"].isna().sum()
if orphans:
    print(f"[!] {orphans} segments annotés introuvables dans les textes (noms de fichiers ?)")

# On retire les segments vides
df = df[df["text"].str.len() > 0].reset_index(drop=True)

# ---------------------------------------------------------------------------
# 5. Écriture du CSV
# ---------------------------------------------------------------------------
df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
print(f"[5] {len(df)} segments écrits dans {OUTPUT_CSV}")
print(f"    Segments sans annotation : {(df['labels'] == '').sum()}")
print(df.head())