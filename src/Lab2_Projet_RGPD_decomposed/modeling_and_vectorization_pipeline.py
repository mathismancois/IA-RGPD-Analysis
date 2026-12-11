'''
Textual caracteristics extraction and supervised classification.

Authors : Maxim SCHWARTZ and Mathis MANCOIS 
'''
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer


def vectorization_tfidf(train, test, show_detail=False):
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )

    X_train = vectorizer.fit_transform(train["text"])
    X_test = vectorizer.transform(test["text"])

    words = vectorizer.get_feature_names_out()
    
    if show_detail:
        print(f"\n[3] Taille du vocabulaire : {len(words)} n-grammes")
        print(f"    X_train : {X_train.shape[0]} segments x {X_train.shape[1]} dimensions")
        print(f"    X_test  : {X_test.shape[0]} segments x {X_test.shape[1]} dimensions")

    return vectorizer, X_train, X_test, words


def tfidf_matrice_structure_analyzer(X_train, show_detail=False):
    # Matrice creuse : presque toutes les cases valent 0
    remplissage = X_train.nnz / (X_train.shape[0] * X_train.shape[1])

    if show_detail:
        print(f"    Cases non nulles : {remplissage:.3%} "
            f"(en moyenne {X_train.nnz / X_train.shape[0]:.0f} n-grammes par segment)")


def idf_order(vectorizer, words, show_detail):
    # ---------------------------------------------------------------------------
    # 4. Poids IDF : quels mots sont communs, lesquels sont rares ?
    #    IDF faible = mot présent partout (peu informatif)
    #    IDF élevé  = mot rare (très discriminant quand il apparaît)
    # ---------------------------------------------------------------------------
    idf_order = np.argsort(vectorizer.idf_)

    if show_detail:
        print("\n[4] 15 n-grammes les plus COMMUNS (IDF faible) :")
        print("   ", [words[i] for i in idf_order[:15]])
        print("    15 n-grammes les plus RARES (IDF élevé) :")
        print("   ", [words[i] for i in idf_order[-15:]])

    return idf_order