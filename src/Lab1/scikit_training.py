#=================
#   IMPORT
#=================
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix
from matplotlib.colors import ListedColormap
import numpy as np

#=================
#   CONSTANTE
#=================
N_SAMPLES = 300
N_FEATURES = 2      # d = 2,
CENTERS = 6         # classes number
CLUSTER_STD = 1.0   # blob dispersion
SEED = 73
TEST_DATA_RATIO = 0.2

#=================
#   MAIN
#=================
X, Labels = make_blobs(
    n_samples=N_SAMPLES,
    n_features=N_FEATURES,
    centers=CENTERS,
    cluster_std=CLUSTER_STD,
    random_state=SEED,
)

print("\nX Array : ", X.shape)                          # (N, d)
print("Labels Array : ", Labels.shape ,"\n")  # Labels of Sample

plt.figure()
plt.scatter(X[:, 0], X[:, 1], c=Labels, s=25)
plt.title(f"Make Blobs — {CENTERS} classes, spreading std ={CLUSTER_STD}")
plt.xlabel("feature 0")
plt.ylabel("feature 1")

X_train, X_test, Labels_train, Labels_test = train_test_split(
    X,
    Labels,
    test_size=TEST_DATA_RATIO,
    random_state=SEED,
    stratify=Labels
)
print(" #== DATA SPLITTING ==# ")
print("Data test RATIO = ", TEST_DATA_RATIO*100,"%")
print("X_train : ", X_train.shape)
print("X_test : ", X_test.shape)
print("Labels_train : ", Labels_train.shape)
print("Labels_test : ", Labels_test.shape, "\n")

#== Classifier v1 ==#
k = 3
classifier1 = KNeighborsClassifier(n_neighbors=k) # values of k to be tested
classifier1.fit(X_train, Labels_train)
print(" #== CLASSIFIER V1 ==# ")
print("train accuracy :", classifier1.score(X_train, Labels_train))
print("test  accuracy :", classifier1.score(X_test, Labels_test), "\n")

#== Classifier v2 ==#
train_acc_p = list()
test_acc_p = list()   # list storing the test set accuracies
test_ks = range(1,25) # values of k to be tested

for k in test_ks:
    classifier2 = KNeighborsClassifier(n_neighbors=k)
    classifier2.fit(X_train, Labels_train)
    train_acc_p.append(classifier2.score(X_train, Labels_train))
    test_acc_p.append(classifier2.score(X_test, Labels_test))

print(" #== CLASSIFIER V2 ==# ")
print("train accuracy :", classifier2.score(X_train, Labels_train))
print("test  accuracy :", classifier2.score(X_test, Labels_test), "\n")

plt.figure()
plt.plot(test_ks, train_acc_p, marker="o", label="train")
plt.plot(test_ks, test_acc_p, marker="s", label="test")
plt.xlabel("k (nombre de voisins)")
plt.ylabel("accuracy")
plt.legend()
plt.grid(alpha=0.1)

#== CLASSIFICATION REPORT ==#
Labels_train_pred = classifier1.predict(X_train)
Labels_test_pred = classifier1.predict(X_test)

cls_report_train = classification_report(Labels_train, Labels_train_pred)
conf_mtrx_train = confusion_matrix(Labels_train, Labels_train_pred)
print("\n #== PRECISION, RECALL, F1-SCORE ==# ")
print("\nClassification TRAINING :\n", cls_report_train)
print("Confusion matrix TRAINING :\n", conf_mtrx_train)

cls_report_test = classification_report(Labels_test, Labels_test_pred)
conf_mtrx_test = confusion_matrix(Labels_test, Labels_test_pred)
print("\nClassification TEST :\n", cls_report_test)
print("Confusion matrix TEST :\n", conf_mtrx_test)

#== DECISION BOUNDARIES ==#
def plot_boundaries(classifier,X,Y,h=0.2):
    x0_min, x0_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    x1_min, x1_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    x0, x1 = np.meshgrid(np.arange(x0_min, x0_max,h),
                         np.arange(x1_min, x1_max,h))
    dataset = np.c_[x0.ravel(),x1.ravel()]
    Z = classifier.predict(dataset)

    # Put the result into a color plot
    Z = Z.reshape(x0.shape)
    plt.figure()
    plt.pcolormesh(x0, x1, Z)

    # Plot also the training points
    plt.scatter(X[:, 0], X[:, 1], c=Y,
                edgecolor='k', s=20)
    plt.xlim(x0.min(), x0.max())
    plt.ylim(x1.min(), x1.max())
plt.figure()
plot_boundaries(classifier1,X_train,Labels_train)

plt.show()



