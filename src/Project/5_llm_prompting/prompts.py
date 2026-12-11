"""
prompts.py — Construction des prompts et lecture des réponses du LLM (étape 5)
==============================================================================

Rôle
----
Tout ce qui concerne le TEXTE échangé avec le LLM :
    - la consigne (system prompt), avec ou sans définition des catégories ;
    - le choix des exemples annotés du train pour le few-shot ;
    - les messages envoyés pour chaque segment ;
    - la lecture de la réponse : extraire une liste de catégories valides,
      ou signaler une réponse invalide.

Pourquoi des prompts en anglais ?
    Les segments sont en anglais, les noms de catégories d'OPP-115 aussi, et les
    LLM suivent en général mieux une consigne écrite dans la langue du texte.

Format de réponse demandé
    Une liste JSON des noms EXACTS des catégories, par exemple :
        ["First Party Collection/Use", "Data Retention"]
    Une réponse sans liste lisible, ou avec un nom inconnu, est comptée invalide.

Déroulé
-------
    Étape 1 : définitions des catégories
    Étape 2 : consigne (system prompt)
    Étape 3 : exemples few-shot
    Étape 4 : messages d'un segment
    Étape 5 : lecture de la réponse

Authors : Maxim SCHWARTZ and Mathis MANCOIS
"""
import json
import re

import numpy as np
import pandas as pd

import llm_config  # noqa: F401  (donne accès à 0_data_preparation)
from config import CATEGORIES
from llm_config import EXAMPLES_SEED, MAX_EXAMPLE_WORDS

# =============================================================================
# ÉTAPE 1 — Définitions des catégories
# =============================================================================
# Reformulées d'après le schéma d'annotation d'OPP-115 (Wilson et al., ACL 2016).
DEFINITIONS = {
    "First Party Collection/Use": "how and why the website or service itself collects and uses user information",
    "Third Party Sharing/Collection": "how user information is shared with, sold to, or collected by third parties "
                                      "(partners, advertisers, service providers)",
    "User Choice/Control": "choices and control options offered to users (opt-in, opt-out, consent, settings)",
    "User Access, Edit and Deletion": "whether and how users can access, edit, correct, or delete their information",
    "Data Retention": "how long user information is stored or kept",
    "Data Security": "how user information is protected (security measures, encryption, breaches)",
    "Policy Change": "whether and how users are informed of changes to the privacy policy",
    "Do Not Track": "whether and how Do Not Track browser signals are honored",
    "International and Specific Audiences": "practices that concern only a specific group of users "
                                            "(children, residents of California, Europe or other countries)",
    "Other": "introductory or generic text, contact information, or practices not covered by the other categories",
}


# =============================================================================
# ÉTAPE 2 — Consigne (system prompt)
# =============================================================================
def system_prompt(variant: str) -> str:
    """
    Consigne donnée au LLM avant chaque segment.

    Args:
        variant: "names" (noms seuls) ou "definitions" (noms + définitions).

    Returns:
        str: texte de la consigne.
    """
    if variant == "names":
        catalogue = "\n".join(f"- {c}" for c in CATEGORIES)
    elif variant == "definitions":
        catalogue = "\n".join(f"- {c}: {DEFINITIONS[c]}" for c in CATEGORIES)
    else:
        raise ValueError(f"Variante de prompt inconnue : {variant}")
    return (
        "You are an expert in privacy law. You classify paragraphs (segments) of website privacy "
        "policies into data practice categories.\n\n"
        f"Categories:\n{catalogue}\n\n"
        "A segment can belong to one or several categories. "
        "Answer ONLY with a JSON list of the exact category names that apply, for example: "
        '["First Party Collection/Use", "Data Retention"]. No explanation.'
    )


# =============================================================================
# ÉTAPE 3 — Exemples few-shot
# =============================================================================
def select_examples(train: pd.DataFrame, k: int, seed: int = EXAMPLES_SEED) -> pd.DataFrame:
    """
    Choisit k exemples annotés du TRAIN pour chaque catégorie.

    Règles :
        - seulement des segments courts (au plus MAX_EXAMPLE_WORDS mots) : le prompt reste raisonnable ;
        - de préférence des segments à UNE seule catégorie (exemples nets), sinon on complète
          avec des segments à plusieurs catégories ;
        - un segment n'est utilisé qu'une fois ;
        - tirage au hasard avec une seed fixe : les mêmes exemples à chaque exécution.
    Les mêmes exemples servent pour TOUS les segments évalués (few-shot statique).

    Args:
        train: segments du train (colonnes text, label_list).
        k: nombre d'exemples par catégorie.
        seed: graine du tirage.

    Returns:
        pd.DataFrame: 10 x k exemples (moins si une catégorie manque d'exemples courts),
        mélangés pour ne pas présenter les catégories dans l'ordre.
    """
    if k == 0:
        return train.iloc[0:0]
    rng = np.random.default_rng(seed)
    short = train[train["text"].str.split().str.len() <= MAX_EXAMPLE_WORDS]
    chosen = []
    for cat in CATEGORIES:
        has_cat = short[short["label_list"].apply(lambda labels, c=cat: c in labels)]
        has_cat = has_cat[~has_cat.index.isin(chosen)]
        single = has_cat[has_cat["label_list"].str.len() == 1]
        pool = list(rng.permutation(single.index.to_numpy())) + \
            list(rng.permutation(has_cat.drop(single.index).index.to_numpy()))
        chosen += pool[:k]
    return train.loc[chosen].sample(frac=1, random_state=seed)


def format_answer(labels) -> str:
    """Réponse attendue pour un exemple : liste JSON des catégories, dans l'ordre de CATEGORIES."""
    return json.dumps([c for c in CATEGORIES if c in labels])


# =============================================================================
# ÉTAPE 4 — Messages d'un segment
# =============================================================================
def build_messages(segment: str, variant: str, examples: pd.DataFrame) -> list:
    """
    Conversation envoyée au LLM pour un segment.

    Structure (format « chat ») :
        system    : la consigne
        user      : exemple 1          } répété pour chaque exemple
        assistant : sa réponse JSON    } (few-shot : le modèle imite ce format)
        ...
        user      : le segment à classer
    Le modèle génère ensuite le message « assistant » suivant.

    Args:
        segment: texte à classer.
        variant: "names" ou "definitions".
        examples: exemples few-shot (vide en zero-shot).

    Returns:
        list: messages au format [{"role": ..., "content": ...}, ...].
    """
    messages = [{"role": "system", "content": system_prompt(variant)}]
    for _, ex in examples.iterrows():
        messages.append({"role": "user", "content": f"Segment: {ex['text']}"})
        messages.append({"role": "assistant", "content": format_answer(ex["label_list"])})
    messages.append({"role": "user", "content": f"Segment: {segment}"})
    return messages


# =============================================================================
# ÉTAPE 5 — Lecture de la réponse
# =============================================================================
_LOWER = {c.lower(): c for c in CATEGORIES}


def _match_category(name: str):
    """
    Retrouve une catégorie à partir d'un nom renvoyé par le LLM.
    Tolère la casse, les espaces et les petites variantes d'écriture
    ("&" pour "and", "Do-Not-Track"), mais refuse un nom inventé.
    """
    key = re.sub(r"\s+", " ", name.strip().strip(".").lower()).replace("&", "and").replace("-", " ")
    for lower, cat in _LOWER.items():
        if key == lower or key == lower.replace("-", " "):
            return cat
    return None


def parse_response(text: str) -> dict:
    """
    Transforme la réponse du LLM en vecteur 0/1 des 10 catégories.

    Étapes :
        1. retirer un éventuel bloc de réflexion <think>...</think> ;
        2. trouver la première liste entre crochets [...] ;
        3. la lire en JSON ; à défaut, découper sur les virgules ;
        4. associer chaque élément à une catégorie connue.
    La réponse est INVALIDE s'il n'y a pas de liste, ou si un élément ne correspond à
    aucune catégorie. Une réponse invalide donne le vecteur nul (aucune catégorie) :
    elle compte comme une erreur dans l'évaluation, comme le demande le protocole.
    Une liste vide [] est valide : le modèle répond « aucune catégorie ».

    Args:
        text: texte généré par le LLM.

    Returns:
        dict: "vector" (liste de 10 entiers 0/1), "valid" (bool), "unknown" (noms non reconnus).
    """
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    match = re.search(r"\[.*?\]", text, flags=re.DOTALL)
    if not match:
        return {"vector": [0] * len(CATEGORIES), "valid": False, "unknown": []}
    try:
        items = json.loads(match.group(0))
        items = [str(x) for x in items] if isinstance(items, list) else []
    except json.JSONDecodeError:
        items = [x.strip().strip("'\"") for x in match.group(0).strip("[]").split(",") if x.strip()]

    found, unknown = set(), []
    for item in items:
        cat = _match_category(item)
        if cat is None:
            unknown.append(item)
        else:
            found.add(cat)
    if unknown:
        return {"vector": [0] * len(CATEGORIES), "valid": False, "unknown": unknown}
    return {"vector": [int(c in found) for c in CATEGORIES], "valid": True, "unknown": []}


if __name__ == "__main__":
    # Auto-test de la lecture des réponses : python prompts.py
    cases = {
        '["First Party Collection/Use", "Data Retention"]': (True, {"First Party Collection/Use", "Data Retention"}),
        'Answer: ["data security"]': (True, {"Data Security"}),
        "<think>hmm</think>\n[\"Do-Not-Track\"]": (True, {"Do Not Track"}),
        '["International & Specific Audiences"]': (True, {"International and Specific Audiences"}),
        "[]": (True, set()),
        "['Policy Change', 'Other']": (True, {"Policy Change", "Other"}),
        '["Cookies"]': (False, set()),
        "This segment is about security.": (False, set()),
    }
    for text, (valid, cats) in cases.items():
        out = parse_response(text)
        got = {c for c, v in zip(CATEGORIES, out["vector"]) if v}
        assert out["valid"] == valid and got == cats, (text, out)
    print(f"[OK] {len(cases)} réponses de test lues correctement")
