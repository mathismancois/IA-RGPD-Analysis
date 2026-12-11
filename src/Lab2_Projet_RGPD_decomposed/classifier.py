'''
Textual caracteristics extraction and supervised classification.

Authors : Maxim SCHWARTZ and Mathis MANCOIS 
'''
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

def classifier_instanciation(X_train, X_test, y_train, y_test, SEED, show_detail=False):
    classifier = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    classifier.fit(X_train, y_train)

    y_pred = classifier.predict(X_test)

    if show_detail:
        print("\nMatrice de confusion :")
        print(confusion_matrix(y_test, y_pred))

        print("\nRapport de classification :")
        print(classification_report(y_test, y_pred, target_names=["Autre", "Cible"], zero_division=0))

    return classifier, y_pred