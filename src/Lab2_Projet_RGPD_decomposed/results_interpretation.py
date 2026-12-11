'''
Try to make visual interpretation of the results.  

Authors : Maxim SCHWARTZ and Mathis MANCOIS 
'''
import numpy as np

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay


def word_discrimination(classifier, vectorizer, show_detail=False, show_plot=False):
    # 1. Récupération des coefficients du modèle et des noms de mots (n-grammes)
    coefficients = classifier.coef_[0]
    feature_names = vectorizer.get_feature_names_out()

    # 2. Tri des indices pour trouver les plus prédictifs
    # Les coefficients les plus grands (positifs) poussent vers la classe 1 (First Party Collection)
    # Les coefficients les plus petits (négatifs) poussent vers la classe 0 (Autre)
    top_positive_idx = coefficients.argsort()[-10:]  # Top 10 pour la cible
    top_negative_idx = coefficients.argsort()[:10]   # Top 10 pour la classe "Autre"

    if show_detail:
        print("\n    Top 10 des n-grammes associés à 'First Party Collection/Use' (Poids positifs) :")
        for idx in top_positive_idx[::-1]:
            print(f"      - {feature_names[idx]} (poids : {coefficients[idx]:.3f})")

        print("\n    Top 10 des n-grammes associés à 'Autre' (Poids négatifs) :")
        for idx in top_negative_idx:
            print(f"      - {feature_names[idx]} (poids : {coefficients[idx]:.3f})")

    # 3. Visualisation graphique (Graphique en barres horizontales)
    plt.figure(figsize=(10, 6))

    # On combine les 10 plus négatifs et les 10 plus positifs pour le graphique
    top_indices = np.concatenate([top_negative_idx, top_positive_idx])
    top_coefficients = coefficients[top_indices]
    top_words = [feature_names[i] for i in top_indices]

    # Couleurs : Rouge pour la classe Autre, Vert pour la classe Cible
    colors = ['firebrick' if c < 0 else 'forestgreen' for c in top_coefficients]

    plt.barh(range(len(top_indices)), top_coefficients, color=colors)
    plt.yticks(range(len(top_indices)), top_words, fontsize=10)
    plt.xlabel("Valeur du coefficient (Régression Logistique)", fontsize=11)
    plt.title("Mots les plus discriminants pour la classification 'First Party Collection'", fontsize=12, fontweight='bold')
    plt.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()

    if show_plot:
        plt.show()


def confusion_matrix(classifier, X_test, y_test, show_plot=False):
    # Graphique de la matrice de confusion
    fig, ax = plt.subplots(figsize=(6, 6))
    ConfusionMatrixDisplay.from_estimator(
        classifier, X_test, y_test,
        display_labels=["Autre (0)", "First Party (1)"],
        cmap=plt.cm.Blues,
        ax=ax,
        values_format='d'
    )
    plt.title("Matrice de Confusion - Régression Logistique", fontsize=12, fontweight='bold')
    plt.grid(False)
    plt.tight_layout()

    if show_plot:
        plt.show()


def predictive_probability_distribution(classifier, X_test, y_test, show_plot=False):
    # Get predictive probabilities for the positive class
    '''
    Display distribution of the predictive probabilities made by the logistical regression.
    '''
    y_prob = classifier.predict_proba(X_test)[:, 1]

    plt.figure(figsize=(9, 5))
    plt.hist(y_prob[y_test == 0], bins=30, alpha=0.6, label='Vraie classe : Autre (0)', color='firebrick', density=True)
    plt.hist(y_prob[y_test == 1], bins=30, alpha=0.6, label='Vraie classe : First Party (1)', color='forestgreen', density=True)

    plt.xlabel("Probabilité prédite par le modèle (Confiance)", fontsize=11)
    plt.ylabel("Densité (mise à l'échelle, aire = 1)", fontsize=11)
    plt.title("Distribution des scores de confiance de la Régression Logistique", fontsize=12, fontweight='bold')
    plt.axvline(x=0.5, color='black', linestyle='--', label='Seuil de décision (0.5)')
    plt.legend(loc='upper center')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()

    if show_plot:
        plt.show()


def ROC_curve(classifier, X_test, y_test, show_plot=False):
    # ROC (Receiver Operating Characteristics)
    '''
    Display model capacity to discriminate two classes, for any decision threshold.

    AUC: Area Under the Curve 
    '''
    fig, ax = plt.subplots(figsize=(8, 6))
    RocCurveDisplay.from_estimator(
        classifier, X_test, y_test,
        ax=ax, name="Régression Logistique", #color="darkorange"
    )
    plt.plot([0, 1], [0, 1], color="navy", linestyle="--", label="Modèle Aléatoire (AUC = 0.5)")
    plt.title("Courbe ROC - Détection 'First Party Collection'", fontsize=12, fontweight='bold')
    plt.xlabel("Taux de Faux Positifs", fontsize=11)
    plt.ylabel("Taux de Vrais Positifs (Rappel)", fontsize=11)
    plt.legend(loc="lower right")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()

    if show_plot:
        plt.show()