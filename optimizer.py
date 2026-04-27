import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

def train_model(pairs_df):

    X = pairs_df[['f1','f2','f3','f4']]
    y = pairs_df['label']

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LogisticRegression(max_iter=1000)

    model.fit(X_train, y_train)

    pairs_df['score'] = model.predict_proba(X)[:,1]

    return model, pairs_df

def adaptive_ranking(pairs_df):

    pairs_df = pairs_df.sort_values(by='score', ascending=False).copy()

    distribution = pairs_df['group'].value_counts(normalize=True)

    H = -np.sum(distribution * np.log(distribution))
    Hmax = np.log(len(distribution))
    H_hat = H / Hmax

    lambda0 = 0.06
    beta = 0.7
    gamma = 0.4

    remaining = pairs_df.copy()
    selected_rows = []

    prev_dist = distribution.copy()

    history = []

    K = min(100, len(pairs_df))

    for step in range(K):

        current_groups = [r['group'] for r in selected_rows]

        if len(current_groups) == 0:
            current_dist = pd.Series(dtype=float)
        else:
            current_dist = pd.Series(current_groups).value_counts(normalize=True)

        best_idx = None
        best_score = -999999

        for idx, row in remaining.iterrows():

            g = row['group']

            observed = current_dist.get(g, 0.01)
            target = distribution.get(g, 0.01)

            skew = abs(np.log(observed / target))

            prev = prev_dist.get(g, 0.01)
            drift = observed * np.log((observed + 1e-8)/(prev + 1e-8))

            lambda_t = lambda0 * (1 + beta * H_hat + gamma * drift)

            reward = 0.04 if observed < target else 0

            adjusted = row['score'] - lambda_t * skew + reward

            if adjusted > best_score:
                best_score = adjusted
                best_idx = idx

        selected_rows.append(remaining.loc[best_idx])

        temp_groups = [r['group'] for r in selected_rows]
        prev_dist = pd.Series(temp_groups).value_counts(normalize=True)

        history.append(best_score)

        remaining = remaining.drop(best_idx)

    adaptive_df = pd.DataFrame(selected_rows)

    return adaptive_df, history