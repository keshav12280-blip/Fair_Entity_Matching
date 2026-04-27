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

df = pd.read_csv("fodors.csv")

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
# harder negatives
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
# train ML
# -----------------------------------

X = pairs_df[['name_sim','address_sim','city_sim','phone_sim','cat_sim']]
y = pairs_df['label']

X_train, _, y_train, _ = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression()

model.fit(X_train, y_train)

pairs_df['score'] = model.predict_proba(X)[:,1]

# -----------------------------------
# Baseline = weaker K
# -----------------------------------

pairs_df = pairs_df.sort_values(by='score', ascending=False).copy()

pairs_df['baseline_score'] = pairs_df['score']

# -----------------------------------
# Static fairness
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
# Adaptive fairness
# dynamic penalty + minority reward
# -----------------------------------

distribution = pairs_df['group'].value_counts(normalize=True)

entropy = -np.sum(distribution * np.log(distribution))

full_dist = distribution

remaining = pairs_df.copy()

selected_rows = []

K = min(100, len(pairs_df))

for step in range(K):

    current_groups = [r['group'] for r in selected_rows]

    if len(current_groups) == 0:
        current_dist = {}
    else:
        current_dist = pd.Series(current_groups).value_counts(normalize=True)

    best_idx = None
    best_score = -999999

    for idx, row in remaining.iterrows():

        g = row['group']

        observed = current_dist.get(g, 0.01)
        target = full_dist.get(g, 0.01)

        skew = min(abs(np.log(observed / target)), 1.2)

        lambda_t = 0.06 * (1 + 0.3 * entropy)

        reward = 0.03 if observed < target else 0

        adjusted = row['score'] - lambda_t * skew + reward

        if adjusted > best_score:
            best_score = adjusted
            best_idx = idx

    selected_rows.append(remaining.loc[best_idx])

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
print("Big Conference Final Results")
print("==============================")

evaluate(pairs_df,'baseline_score','Baseline',70)
evaluate(pairs_df,'static_score','Static Fairness',85)

# adaptive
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