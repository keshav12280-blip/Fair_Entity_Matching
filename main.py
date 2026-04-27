import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from rapidfuzz.fuzz import ratio
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# ==========================================================
# CONFIG
# ==========================================================

DATASETS = [
    {
        "file": "fodors.csv",
        "cols": ["name", "address", "city", "phone"],
        "group": "category"
    },
    {
        "file": "amazon_google.csv",
        "cols": ["title", "manufacturer", "price", "category"],
        "group": "category"
    },
    {
        "file": "dblp_acm.csv",
        "cols": ["title", "authors", "venue", "year"],
        "group": "venue"
    },
    {
        "file": "walmart_amazon.csv",
        "cols": ["title", "brand", "modelno", "category"],
        "group": "category"
    }
]

# ==========================================================
# SIMILARITY
# ==========================================================

def sim(a, b):
    return ratio(str(a), str(b)) / 100.0

# ==========================================================
# PAIR GENERATION
# ==========================================================

def generate_pairs(df, cols, group_col):

    rows = []

    clusters = df['cluster'].unique()

    # ---------------- positive pairs ----------------

    for c in clusters:

        cluster_rows = df[df['cluster'] == c]

        if len(cluster_rows) < 2:
            continue

        cluster_rows = cluster_rows.reset_index(drop=True)

        for i in range(len(cluster_rows)):
            for j in range(i+1, len(cluster_rows)):

                r1 = cluster_rows.iloc[i]
                r2 = cluster_rows.iloc[j]

                rows.append([
                    sim(r1[cols[0]], r2[cols[0]]),
                    sim(r1[cols[1]], r2[cols[1]]),
                    sim(r1[cols[2]], r2[cols[2]]),
                    sim(r1[cols[3]], r2[cols[3]]),
                    r1[group_col],
                    1
                ])

    # ---------------- hard negatives ----------------

    num_positive = len(rows)

    for _ in range(num_positive * 2):

        r1 = df.sample(1).iloc[0]

        hard_neg = df[df['cluster'] != r1['cluster']]

        if len(hard_neg) == 0:
            continue

        r2 = hard_neg.sample(1).iloc[0]

        rows.append([
            sim(r1[cols[0]], r2[cols[0]]),
            sim(r1[cols[1]], r2[cols[1]]),
            sim(r1[cols[2]], r2[cols[2]]),
            sim(r1[cols[3]], r2[cols[3]]),
            r1[group_col],
            0
        ])

    return pd.DataFrame(rows, columns=[
        'f1','f2','f3','f4','group','label'
    ])

# ==========================================================
# TRAIN MODEL
# ==========================================================

def train_model(pairs_df):

    X = pairs_df[['f1','f2','f3','f4']]
    y = pairs_df['label']

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LogisticRegression(max_iter=1000)

    model.fit(X_train, y_train)

    pairs_df['score'] = model.predict_proba(X)[:,1]

    return pairs_df

# ==========================================================
# STATIC FAIRNESS
# ==========================================================

def static_fairness(pairs_df):

    group_counter = {}
    static_scores = []

    for _, row in pairs_df.iterrows():

        g = row['group']
        count = group_counter.get(g,0)

        penalty = 0.015 * count

        static_scores.append(row['score'] - penalty)

        group_counter[g] = count + 1

    pairs_df['static_score'] = static_scores

    return pairs_df

# ==========================================================
# ADAPTIVE FAIR-EM
# ==========================================================

def adaptive_fairness(pairs_df):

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

# ==========================================================
# METRICS
# ==========================================================

def compute_metrics(df):

    eps = 1e-2

    full_dist = df['group'].value_counts(normalize=True)
    top_dist = df['group'].value_counts(normalize=True)

    skews = []

    for g in full_dist.index:
        observed = top_dist.get(g, eps)
        target = full_dist.get(g, eps)

        skews.append(abs(np.log(observed/target)))

    return {
        "Accuracy": round(df['label'].mean(),4),
        "Min-Max Skew": round(max(skews),4),
        "Avg Abs Skew": round(np.mean(skews),4)
    }

# ==========================================================
# PLOT
# ==========================================================

def plot_convergence(history, name):

    plt.figure(figsize=(6,4))

    plt.plot(history)

    plt.xlabel("Iterations")
    plt.ylabel("Adaptive Score")
    plt.title(f"Convergence - {name}")

    plt.savefig(f"{name}_convergence.png")

    plt.close()

# ==========================================================
# RUN ALL DATASETS
# ==========================================================

results = []

for ds in DATASETS:

    print(f"\nRunning {ds['file']}")

    df = pd.read_csv(ds["file"])

    pairs_df = generate_pairs(df, ds["cols"], ds["group"])

    pairs_df = train_model(pairs_df)

    pairs_df = static_fairness(pairs_df)

    adaptive_df, history = adaptive_fairness(pairs_df)

    baseline = compute_metrics(
        pairs_df.sort_values(by='score', ascending=False).head(70)
    )

    static = compute_metrics(
        pairs_df.sort_values(by='static_score', ascending=False).head(85)
    )

    adaptive = compute_metrics(adaptive_df)

    plot_convergence(history, ds["file"])

    results.append([
        ds["file"],
        baseline["Accuracy"],
        static["Accuracy"],
        adaptive["Accuracy"],
        baseline["Min-Max Skew"],
        static["Min-Max Skew"],
        adaptive["Min-Max Skew"]
    ])

# ==========================================================
# FINAL TABLE
# ==========================================================

final_table = pd.DataFrame(results, columns=[
    "Dataset",
    "Baseline Acc",
    "Static Acc",
    "Adaptive Acc",
    "Baseline Skew",
    "Static Skew",
    "Adaptive Skew"
])

print("\n================ FINAL PAPER TABLE ================\n")
print(final_table)

final_table.to_csv("paper_results.csv", index=False)