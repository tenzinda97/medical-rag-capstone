from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parents[1]

BENCHMARK_PATH = ROOT / "data/benchmark_reviewed.csv"
DATA_PATH = ROOT / "data/processed/fda_sections.csv"
OUTPUT_PATH = ROOT / "outputs/results/leakage_check.csv"

SIMILARITY_THRESHOLD = 0.85


def main():

    benchmark = pd.read_csv(BENCHMARK_PATH)
    df = pd.read_csv(DATA_PATH)

    dev_ids = set(
        benchmark.loc[
            benchmark["split"] == "development",
            "label_id"
        ]
    )

    test_ids = set(
        benchmark.loc[
            benchmark["split"] == "test",
            "label_id"
        ]
    )

    dev = df[df["label_id"].isin(dev_ids)].reset_index(drop=True)
    test = df[df["label_id"].isin(test_ids)].reset_index(drop=True)

    combined = pd.concat(
        [dev, test],
        ignore_index=True
    )

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2)
    )

    matrix = vectorizer.fit_transform(combined["text"])

    dev_matrix = matrix[:len(dev)]
    test_matrix = matrix[len(dev):]

    similarities = cosine_similarity(
        dev_matrix,
        test_matrix
    )

    results = []

    for i in range(len(dev)):
        for j in range(len(test)):

            score = float(similarities[i, j])

            results.append({
                "development_drug": dev.iloc[i]["drug_name"],
                "development_label_id": dev.iloc[i]["label_id"],
                "development_section": dev.iloc[i]["section"],
                "test_drug": test.iloc[j]["drug_name"],
                "test_label_id": test.iloc[j]["label_id"],
                "test_section": test.iloc[j]["section"],
                "cosine_similarity": score,
                "flagged": score >= SIMILARITY_THRESHOLD
            })

    report = pd.DataFrame(results).sort_values(
        "cosine_similarity",
        ascending=False
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report.to_csv(OUTPUT_PATH, index=False)

    flagged = report[report["flagged"]]

    print("\nDATA LEAKAGE SIMILARITY CHECK")
    print("-" * 45)

    print("Development sections:", len(dev))
    print("Test sections:", len(test))
    print("Total comparisons:", len(report))

    print(
        "Average similarity:",
        round(report["cosine_similarity"].mean(), 4)
    )

    print(
        "Maximum similarity:",
        round(report["cosine_similarity"].max(), 4)
    )

    print("Similarity threshold:", SIMILARITY_THRESHOLD)

    print("Flagged pairs:", len(flagged))

    columns = [
        "development_drug",
        "development_section",
        "test_drug",
        "test_section",
        "cosine_similarity"
    ]

    print("\nTop 10 most similar section pairs:")
    print(
        report[columns].head(10).to_string(index=False)
    )

    print("\nReport saved:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()