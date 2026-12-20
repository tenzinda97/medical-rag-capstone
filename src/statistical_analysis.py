from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

from scipy.stats import binomtest


ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    ROOT / "outputs/results/"
    "final_retrieval_trials_test_both_size1000_k10.csv"
)

OUTPUT_PATH = (
    ROOT / "outputs/results/statistical_results.csv"
)

ALPHA = 0.05


def grouped_permutation_test(differences, groups):

    grouped = (
        pd.DataFrame({
            "difference": differences,
            "drug": groups
        })
        .groupby("drug")["difference"]
        .mean()
        .to_numpy()
    )

    observed = abs(grouped.mean())

    statistics = []

    for signs in product([-1, 1], repeat=len(grouped)):

        statistic = abs(
            np.mean(grouped * np.array(signs))
        )

        statistics.append(statistic)

    p_value = np.mean(
        np.array(statistics) >= observed - 1e-12
    )

    return float(p_value)


def main():

    df = pd.read_csv(INPUT_PATH)

    paired = df.pivot(
        index=["question_id", "drug_name"],
        columns="method",
        values=[
            "evidence_hit_at_k",
            "evidence_mrr_at_k",
            "latency_ms_top10_query"
        ]
    )

    assert len(paired) == 30
    assert not paired.isna().any().any()

    groups = paired.index.get_level_values(
        "drug_name"
    )

    results = []

    # 1. Evidence Hit@10: exact McNemar test

    tfidf_hit = paired[
        ("evidence_hit_at_k", "tfidf")
    ]

    semantic_hit = paired[
        ("evidence_hit_at_k", "semantic")
    ]

    tfidf_only = int(
        ((tfidf_hit == 1) & (semantic_hit == 0)).sum()
    )

    semantic_only = int(
        ((tfidf_hit == 0) & (semantic_hit == 1)).sum()
    )

    both_correct = int(
        ((tfidf_hit == 1) & (semantic_hit == 1)).sum()
    )

    both_incorrect = int(
        ((tfidf_hit == 0) & (semantic_hit == 0)).sum()
    )

    discordant = tfidf_only + semantic_only

    p_value = (
        binomtest(
            tfidf_only,
            discordant,
            p=0.5
        ).pvalue
        if discordant else 1.0
    )

    results.append({
        "metric": "Evidence Hit@10",
        "test": "Exact McNemar (exploratory)",
        "tfidf_mean": tfidf_hit.mean(),
        "semantic_mean": semantic_hit.mean(),
        "difference": (
            semantic_hit.mean() - tfidf_hit.mean()
        ),
        "p_value": p_value,
        "significant": p_value < ALPHA
    })

    print("\nPAIRED RETRIEVAL OUTCOMES")
    print("-" * 45)

    print("Both successful:", both_correct)
    print("TF-IDF only:", tfidf_only)
    print("Semantic only:", semantic_only)
    print("Both unsuccessful:", both_incorrect)

    # 2. MRR and latency comparisons

    metrics = {
        "evidence_mrr_at_k": "Evidence MRR",
        "latency_ms_top10_query": "Latency (ms)"
    }

    for metric, name in metrics.items():

        tfidf = paired[(metric, "tfidf")]
        semantic = paired[(metric, "semantic")]

        differences = semantic - tfidf

        p_value = grouped_permutation_test(
            differences.to_numpy(),
            groups.to_numpy()
        )

        results.append({
            "metric": name,
            "test": "Drug-grouped paired permutation",
            "tfidf_mean": tfidf.mean(),
            "semantic_mean": semantic.mean(),
            "difference": differences.mean(),
            "p_value": p_value,
            "significant": p_value < ALPHA
        })

    summary = pd.DataFrame(results)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    summary.to_csv(OUTPUT_PATH, index=False)

    print("\nSTATISTICAL ANALYSIS RESULTS")
    print("-" * 45)

    print("Paired questions:", len(paired))
    print("Unique drugs:", groups.nunique())
    print("Significance level:", ALPHA)

    print(
        summary.round(4).to_string(index=False)
    )

    print("\nResults saved:")
    print(OUTPUT_PATH)

    print(
        "\nNOTE: Statistical findings are exploratory "
        "given the small number of drug groups."
    )

    print(
        "P-values are unadjusted for multiple comparisons."
    )


if __name__ == "__main__":
    main()