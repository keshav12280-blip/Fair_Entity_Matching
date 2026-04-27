import numpy as np

def evaluate(df, name):

    eps = 1e-2

    full_dist = df['group'].value_counts(normalize=True)
    top_dist = df['group'].value_counts(normalize=True)

    skews = []

    for g in full_dist.index:
        observed = top_dist.get(g, eps)
        target = full_dist.get(g, eps)

        skews.append(abs(np.log(observed/target)))

    print(f"\n{name}")
    print(f"Accuracy              : {df['label'].mean():.4f}")
    print(f"Min-Max Skew          : {max(skews):.4f}")
    print(f"Average Absolute Skew : {np.mean(skews):.4f}")

def evaluate_all(pairs_df, adaptive_df):

    evaluate(pairs_df.sort_values(by='score', ascending=False).head(70), "Baseline")
    evaluate(adaptive_df, "Adaptive Fairness")