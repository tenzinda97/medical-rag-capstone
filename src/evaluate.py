"""Final evaluation of TF-IDF and semantic retrieval."""

import argparse
import time
from pathlib import Path

import pandas as pd

from .chunking import chunk_sections
from .retrieval import Retriever


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data/processed/fda_sections.csv"
BENCHMARK_PATH = ROOT / "data/benchmark_reviewed.csv"

OUTPUT_DIR = ROOT / "outputs/results"

CHUNK_SIZES = [250, 500, 1000]
TOP_K_VALUES = [3, 5, 10]
OVERLAP = 30


def normalize_text(text):
    return " ".join(str(text).split()).casefold()


def section_relevant(chunk, question):

    return (
        chunk["label_id"] == question.label_id
        and chunk["section"] == question.relevant_section
    )


def evidence_relevant(chunk, question):

    return (
        section_relevant(chunk, question)
        and normalize_text(question.supporting_passage)
        in normalize_text(chunk["text"])
    )


def calculate_metrics(relevance, k, total_relevant):

    top_results = relevance[:k]

    ranks = [
        i + 1
        for i, relevant in enumerate(top_results)
        if relevant
    ]

    relevant_count = sum(top_results)

    return {
        "hit": int(bool(ranks)),

        "recall": (
            relevant_count / total_relevant
            if total_relevant else 0
        ),

        "precision": relevant_count / k,

        "mrr": (
            1 / ranks[0] if ranks else 0
        )
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--method",
        choices=["tfidf", "semantic", "both"],
        default="both"
    )

    parser.add_argument(
        "--split",
        choices=["development", "test", "all"],
        default="development"
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        choices=CHUNK_SIZES,
        default=None
    )

    parser.add_argument(
        "--top-k",
        type=int,
        choices=TOP_K_VALUES,
        default=None
    )

    args = parser.parse_args()

    data = pd.read_csv(
        DATA_PATH,
        dtype={"label_id": str}
    )

    benchmark = pd.read_csv(
        BENCHMARK_PATH,
        dtype={"label_id": str}
    )

    verified = benchmark[
        benchmark["verified"]
        .fillna("")
        .str.upper()
        .eq("YES")
    ].copy()

    if verified.empty:
        raise SystemExit("No verified questions found.")

    if verified["question_id"].duplicated().any():
        raise SystemExit("Duplicate question IDs found.")

    required_fields = [
        "question",
        "label_id",
        "relevant_section",
        "supporting_passage",
        "split"
    ]

    for field in required_fields:

        if verified[field].fillna("").astype(str).str.strip().eq("").any():
            raise SystemExit(
                f"Missing benchmark value: {field}"
            )

    if args.split != "all":

        verified = verified[
            verified["split"] == args.split
        ].copy()

    if verified.empty:
        raise SystemExit(
            "No questions found for the selected split."
        )

    available = set(
        zip(data["label_id"], data["section"])
    )

    for q in verified.itertuples(index=False):

        if (q.label_id, q.relevant_section) not in available:

            raise SystemExit(
                f"Invalid source record: {q.question_id}"
            )

    methods = (
        ["tfidf", "semantic"]
        if args.method == "both"
        else [args.method]
    )

    sizes = (
        [args.chunk_size]
        if args.chunk_size
        else CHUNK_SIZES
    )

    k_values = (
        [args.top_k]
        if args.top_k
        else TOP_K_VALUES
    )

    trials = []

    print("\nFINAL RETRIEVAL EVALUATION")
    print("-" * 50)

    print("Benchmark split:", args.split)
    print("Verified questions:", len(verified))

    for size in sizes:

        chunks = pd.DataFrame(
            chunk_sections(
                data,
                size,
                overlap=OVERLAP
            )
        ).to_dict("records")

        # Count designated relevant chunks
        # before executing retrieval.

        ground_truth = {}

        for q in verified.itertuples(index=False):

            section_total = sum(
                section_relevant(chunk, q)
                for chunk in chunks
            )

            evidence_total = sum(
                evidence_relevant(chunk, q)
                for chunk in chunks
            )

            if evidence_total == 0:

                raise SystemExit(
                    f"No evidence chunk for "
                    f"{q.question_id}, size={size}"
                )

            ground_truth[q.question_id] = (
                section_total,
                evidence_total
            )

        for method in methods:

            print(
                f"\nIndexing {len(chunks)} chunks "
                f"| Size: {size} "
                f"| Method: {method}"
            )

            retriever = Retriever(chunks, method)

            # Warm-up search excluded from timing.
            retriever.search(
                str(verified.iloc[0]["question"]),
                k=10
            )

            for q in verified.itertuples(index=False):

                start = time.perf_counter()

                found = retriever.search(
                    str(q.question),
                    k=10
                )

                latency_ms = (
                    time.perf_counter() - start
                ) * 1000

                section_matches = [
                    int(section_relevant(chunk, q))
                    for chunk in found
                ]

                evidence_matches = [
                    int(evidence_relevant(chunk, q))
                    for chunk in found
                ]

                section_total, evidence_total = (
                    ground_truth[q.question_id]
                )

                for k in k_values:

                    section_metrics = calculate_metrics(
                        section_matches,
                        k,
                        section_total
                    )

                    evidence_metrics = calculate_metrics(
                        evidence_matches,
                        k,
                        evidence_total
                    )

                    trials.append({

                        "question_id": q.question_id,
                        "drug_name": q.drug_name,
                        "split": q.split,
                        "relevant_section": q.relevant_section,

                        "method": method,
                        "chunk_size": size,
                        "top_k": k,

                        "section_hit_at_k":
                            section_metrics["hit"],

                        "section_recall_at_k":
                            section_metrics["recall"],

                        "section_precision_at_k":
                            section_metrics["precision"],

                        "section_mrr_at_k":
                            section_metrics["mrr"],

                        "evidence_hit_at_k":
                            evidence_metrics["hit"],

                        "evidence_recall_at_k":
                            evidence_metrics["recall"],

                        "evidence_precision_at_k":
                            evidence_metrics["precision"],

                        "evidence_mrr_at_k":
                            evidence_metrics["mrr"],

                        "latency_ms_top10_query":
                            latency_ms
                    })

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results = pd.DataFrame(trials)

    summary = results.groupby(
        ["split", "method", "chunk_size", "top_k"],
        as_index=False
    ).agg(

        questions=("question_id", "count"),

        section_hit_rate=("section_hit_at_k", "mean"),

        section_recall=("section_recall_at_k", "mean"),

        section_precision=("section_precision_at_k", "mean"),

        section_mrr=("section_mrr_at_k", "mean"),

        evidence_hit_rate=("evidence_hit_at_k", "mean"),

        evidence_recall=("evidence_recall_at_k", "mean"),

        evidence_precision=("evidence_precision_at_k", "mean"),

        evidence_mrr=("evidence_mrr_at_k", "mean"),

        mean_latency_ms=("latency_ms_top10_query", "mean")
    )

    suffix = f"{args.split}_{args.method}"

    if args.chunk_size:
        suffix += f"_size{args.chunk_size}"

    if args.top_k:
        suffix += f"_k{args.top_k}"

    trials_path = (
        OUTPUT_DIR / f"final_retrieval_trials_{suffix}.csv"
    )

    summary_path = (
        OUTPUT_DIR / f"final_retrieval_summary_{suffix}.csv"
    )

    results.to_csv(trials_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("\nFINAL RETRIEVAL RESULTS")
    print("-" * 50)

    print(summary.round(4).to_string(index=False))

    print("\nTotal trial rows:", len(results))

    print("\nResults saved:")
    print(trials_path)
    print(summary_path)

    print(
        "\nNOTE: Evidence relevance is defined "
        "using verified supporting passages."
    )

    print(
        "Other valid passages may exist."
    )

    print(
        "Latency measures one Top-10 search, "
        "shared across K settings."
    )


if __name__ == "__main__":
    main()