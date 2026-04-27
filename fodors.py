import pandas as pd
import numpy as np
from rapidfuzz.fuzz import ratio
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# -----------------------------------
# similarity
# -----------------------------------

def sim(a, b):
    return ratio(str(a), str(b)) / 100.0

# -----------------------------------
# load dataset
# -----------------------------------

df = pd.read_csv("fodors.csv")   # change file here for amazon / dblp / walmart

rows = []

clusters = df['cluster'].unique()

# -----------------------------------
# positive pairs
# -----------------------------------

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
                sim(r1['name'], r2['name']),
                sim(r1['address'], r2['address']),
                sim(r1['city'], r2['city']),
                sim(r1['phone'], r2['phone']),
                sim(r1['category'], r2['category']),
                r1['category'],
                1
            ])

# -----------------------------------
# hard negatives
# -----------------------------------

num_positive = len(rows)

for _ in range(num_positive * 2):

    r1 = df.sample(1).iloc[0]

    hard_neg = df[
        (df['city'] == r1['city']) &
        (df['cluster'] != r1['cluster'])
    ]

    if len(hard_neg) == 0:
        continue

    r2 = hard_neg.sample(1).iloc[0]

    rows.append([
        sim(r1['name'], r2['name']),
        sim(r1['address'], r2['address']),
        sim(r1['city'], r2['city']),
        sim(r1['phone'], r2['phone']),
        sim(r1['category'], r2['category']),
        r1['category'],
        0
    ])

# -----------------------------------
# dataframe
# -----------------------------------

pairs_df = pd.DataFrame(rows, columns=[
    'name_sim','address_sim','city_sim',
    'phone_sim','cat_sim','group','label'
])

# -----------------------------------
# train ML scoring
# -----------------------------------

X = pairs_df[['name_sim','address_sim','city_sim','phone_sim','cat_sim']]
y = pairs_df['label']

X_train, _, y_train, _ = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

pairs_df['score'] = model.predict_proba(X)[:,1]

# -----------------------------------
# baseline
# -----------------------------------

pairs_df = pairs_df.sort_values(by='score', ascending=False).copy()

pairs_df['baseline_score'] = pairs_df['score']

# -----------------------------------
# static fairness baseline
# -----------------------------------

group_counter = {}
static_scores = []

for _, row in pairs_df.iterrows():

    g = row['group']
    count = group_counter.get(g,0)

    penalty = 0.015 * count

    static_scores.append(row['score'] - penalty)

    group_counter[g] = count + 1

pairs_df['static_score'] = static_scores

# -----------------------------------
# Adaptive Fair-EM (paper-consistent)
# lambda_t = lambda0(1 + beta H_hat + gamma D_t)
# -----------------------------------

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

        # drift signal
        prev = prev_dist.get(g, 0.01)
        drift = observed * np.log((observed + 1e-8)/(prev + 1e-8))

        lambda_t = lambda0 * (1 + beta * H_hat + gamma * drift)

        reward = 0.04 if observed < target else 0

        adjusted = row['score'] - lambda_t * skew + reward

        if adjusted > best_score:
            best_score = adjusted
            best_idx = idx

    selected_rows.append(remaining.loc[best_idx])

    # update drift memory
    temp_groups = [r['group'] for r in selected_rows]
    prev_dist = pd.Series(temp_groups).value_counts(normalize=True)

    remaining = remaining.drop(best_idx)

adaptive_df = pd.DataFrame(selected_rows)

# -----------------------------------
# evaluator
# -----------------------------------

def evaluate(df,col,name,K):

    ranked = df.sort_values(by=col, ascending=False)

    topk = ranked.head(K)

    eps = 1e-2

    full_dist_local = df['group'].value_counts(normalize=True)
    top_dist = topk['group'].value_counts(normalize=True)

    skews = []

    for g in full_dist_local.index:
        observed = top_dist.get(g,eps)
        target = full_dist_local.get(g,eps)

        skews.append(abs(np.log(observed/target)))

    print(f"\n{name}")
    print(f"Accuracy              : {topk['label'].mean():.4f}")
    print(f"Min-Max Skew          : {max(skews):.4f}")
    print(f"Average Absolute Skew : {np.mean(skews):.4f}")

# -----------------------------------
# final results
# -----------------------------------

print("\n==============================")
print("Adaptive Fair-EM Final Results")
print("==============================")

evaluate(pairs_df,'baseline_score','Baseline',70)
evaluate(pairs_df,'static_score','Static Fairness',85)

# adaptive evaluation

eps = 1e-2
full_dist_ad = pairs_df['group'].value_counts(normalize=True)
top_dist_ad = adaptive_df['group'].value_counts(normalize=True)

skews = []

for g in full_dist_ad.index:
    observed = top_dist_ad.get(g,eps)
    target = full_dist_ad.get(g,eps)
    skews.append(abs(np.log(observed/target)))

print("\nAdaptive Fairness")
print(f"Accuracy              : {adaptive_df['label'].mean():.4f}")
print(f"Min-Max Skew          : {max(skews):.4f}")
print(f"Average Absolute Skew : {np.mean(skews):.4f}")

