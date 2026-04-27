from datasets import load_data, generate_pairs
from similarity import compute_features
from optimizer import train_model, adaptive_ranking
from metrics import evaluate_all
from plots import plot_convergence

def run_experiment(file, c1, c2, c3, c4, group_col):

    df = load_data(file)

    pairs = generate_pairs(df)

    pairs_df = compute_features(pairs, c1, c2, c3, c4, group_col)

    model, pairs_df = train_model(pairs_df)

    adaptive_df, history = adaptive_ranking(pairs_df)

    evaluate_all(pairs_df, adaptive_df)

    plot_convergence(history, file)