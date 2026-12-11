'''
Dummy baseline instanciation.

Authors : Maxim SCHWARTZ and Mathis MANCOIS 
'''
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report


def dummy_baseline_evaluation(X_train, X_test, y_train, y_test, show_detail=False):
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)

    if show_detail:
        print("\n[3] Baseline (classe majoritaire) :")
        print(classification_report(y_test, dummy.predict(X_test), target_names=["Autre", "Cible"], zero_division=0))

    return dummy