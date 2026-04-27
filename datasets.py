from runner import run_experiment

datasets = [
    ("fodors.csv", "name", "address", "city", "phone", "category"),
    ("amazon_google.csv", "title", "manufacturer", "price", "category", "category"),
    ("dblp_acm.csv", "title", "authors", "venue", "year", "venue"),
    ("walmart_amazon.csv", "title", "brand", "modelno", "category", "category")
]

for ds in datasets:
    print(f"\nRunning dataset: {ds[0]}")
    run_experiment(*ds)