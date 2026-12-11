'''
Get the datafile to instanciate the training and the tests.  

Authors : Maxim SCHWARTZ and Mathis MANCOIS 
'''
from sklearn.model_selection import GroupShuffleSplit


def split_by_policies(dataFile, SEED=None):
    if SEED==None:
        raise ValueError("SEED not given.")

    gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=SEED)
    X_train, X_test = next(gss.split(dataFile["text"], dataFile["y"], groups=dataFile["policy"]))

    return X_train, X_test


def instanciate_training_test(X_train, X_test, dataFile, show_detail=False):
    train, test = dataFile.iloc[X_train], dataFile.iloc[X_test]

    X_train, y_train = train["text"], train["y"]
    X_test, y_test = test["text"], test["y"]

    if show_detail:
        print(f"\n[2] Train : {len(train)} segments ({train['policy'].nunique()} politiques)")
        print(f"    Test  : {len(test)} segments ({test['policy'].nunique()} politiques)")

    return train, test, X_train, X_test, y_train, y_test