'''
Helper to extract CSV data, categorize by label and apply binary labels.  

Authors : Maxim SCHWARTZ and Mathis MANCOIS 
'''
import pandas as pd

def extraction_helper(INPUT_CSV=None, LABEL_SEP=None, TARGET=None, show_detail=False):
    if INPUT_CSV==None or LABEL_SEP==None or TARGET==None:
        raise ValueError("Constants not instanciated.")

    dataFile = pd.read_csv(INPUT_CSV, encoding="utf-8", keep_default_na=False)

    # Labels are gathered into categories ("" --> empty)
    dataFile["labels"] = dataFile["labels"].apply(lambda s: set(s.split(LABEL_SEP)) if s else set())
    # Binary label: 1 if TARGET is from the segment category
    dataFile["y"] = dataFile["labels"].apply(lambda s: int(TARGET in s))

    if show_detail:
        print(f"[1] {len(dataFile)} segments, {dataFile['policy'].nunique()} politiques")
        print(f"    Proportion de '{TARGET}' : {dataFile['y'].mean():.1%}")
        print(dataFile[["policy", "segment_id", "text", "y"]].head())

    return dataFile