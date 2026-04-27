import pandas as pd
from rapidfuzz.fuzz import ratio

def sim(a, b):
    return ratio(str(a), str(b)) / 100.0

def compute_features(pairs, c1, c2, c3, c4, group_col):

    rows = []

    for r1, r2, label in pairs:

        rows.append([
            sim(r1[c1], r2[c1]),
            sim(r1[c2], r2[c2]),
            sim(r1[c3], r2[c3]),
            sim(r1[c4], r2[c4]),
            r1[group_col],
            label
        ])

    return pd.DataFrame(rows, columns=[
        'f1','f2','f3','f4','group','label'
    ])