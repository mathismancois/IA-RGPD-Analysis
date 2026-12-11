import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix

import ipdb


def data_evaluation(cluster_std, show_CP=False, show_kneighbors=False):
    x,y = make_blobs(n_samples=200,n_features=2,centers=5, random_state=40, cluster_std=cluster_std )

    if show_CP:
        plt.scatter(x[:,0], x[:,1],c=y, cmap='viridis', edgecolor='k')
        plt.title("Generate cloud points")
        plt.xlabel("Feature 1")
        plt.ylabel("Feature 2")
        plt.show()

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    print("Train shapes:", x_train.shape, y_train.shape)
    print("Test shapes:", x_test.shape, y_test.shape)

    # Train the classifier with k=1
    k = 1
    classifier = KNeighborsClassifier(n_neighbors=k)
    classifier.fit(x_train, y_train)

    print(f"Train accuracy (k=1): {classifier.score(x_train, y_train):.3f}")
    print(f"Test accuracy (k=1): {classifier.score(x_test, y_test):.3f}")

    k_neighbors_evaluation(show_kneighbors, x_train, x_test, y_train, y_test)


def k_neighbors_evaluation(show_kneighbors=False, x_train=None, x_test=None, y_train=None, y_test=None):
    # - Train classifiers with varying k.
    train_acc_p = list()
    test_acc_p = list()   # list storing the test set accuracies
    test_ks = range(1, 25) # values of k to be tested

    for val_k in test_ks:
        classifier = KNeighborsClassifier(n_neighbors=val_k)
        classifier.fit(x_train, y_train)
        train_acc_p.append(classifier.score(x_train, y_train))
        test_acc_p.append(classifier.score(x_test, y_test))

    # Plot the train and test accuracies against k
    if show_kneighbors:
        plt.plot(test_ks, train_acc_p, label='Train Accuracy', marker='o')
        plt.plot(test_ks, test_acc_p, label='Test Accuracy', marker='o')
        plt.xlabel('Number of Neighbors (k)')
        plt.ylabel('Accuracy')
        plt.title('KNN Accuracy vs. k')
        plt.legend()
        plt.grid(True)
        plt.show()

    # Retrain with an optimal k
    best_clf = KNeighborsClassifier(n_neighbors=5)
    best_clf.fit(x_train, y_train)
    y_pred = best_clf.predict(x_test)

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Correction de la signature de la fonction avec le paramètre title
    def plot_boundaries(classifier, X, Y, h=0.2, title="Decision Boundary"):
        x0_min, x0_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        x1_min, x1_max = X[:, 1].min() - 1, X[:, 1].max() + 1
        x0, x1 = np.meshgrid(np.arange(x0_min, x0_max, h),
                             np.arange(x1_min, x1_max, h))
        dataset = np.c_[x0.ravel(), x1.ravel()]
        Z = classifier.predict(dataset)

        # Put the result into a color plot
        Z = Z.reshape(x0.shape)
        plt.figure()
        plt.pcolormesh(x0, x1, Z, cmap='viridis', alpha=0.3)

        # Plot also the training points
        plt.scatter(X[:, 0], X[:, 1], c=Y, cmap='viridis', edgecolor='k', s=20)
        plt.xlim(x0.min(), x0.max())
        plt.ylim(x1.min(), x1.max())
        plt.title(title)
        
        # Afficher la figure seulement si l'option est activée
        if show_kneighbors:
            plt.show()

    # Small k (Highly complex, jagged boundaries = Overfitting)
    clf_small = KNeighborsClassifier(n_neighbors=1).fit(x_train, y_train)
    plot_boundaries(clf_small, x_train, y_train, title="KNN (k=1)")

    # Large k (Smoother, simpler boundaries = More generalization)
    clf_large = KNeighborsClassifier(n_neighbors=20).fit(x_train, y_train)
    plot_boundaries(clf_large, x_train, y_train, title="KNN (k=20)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Évaluation de modèle KNN et affichage des données.")
    parser.add_argument(
        "--cluster_std",
        type=float,
        default=0.1,
        action="store",
        help="Set the spread of cloud's points"
    )
    parser.add_argument(
        "--show_CP",
        action="store_true",
        help="Display cloud plot."
    )
    parser.add_argument(
        "--show_kneighbors",
        action="store_true",
        help="Display k neighbors comparison plot."
    )
    
    args = parser.parse_args()

    data_evaluation(args.cluster_std, args.show_CP, args.show_kneighbors)