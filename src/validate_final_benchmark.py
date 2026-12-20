from pathlib import Path
import pandas as pd

from src.chunking import chunk_sections


ROOT = Path(__file__).resolve().parents[1]

BENCHMARK_PATH = ROOT / "data/benchmark_reviewed.csv"
DATA_PATH = ROOT / "data/processed/fda_sections.csv"
OUTPUT_PATH = ROOT / "outputs/results/benchmark_reviewed_validation.csv"

CHUNK_SIZES = [250, 500, 1000]
OVERLAP = 30


def normalize_text(text):
    return " ".join(str(text).split()).casefold()


def main():

    benchmark = pd.read_csv(
        BENCHMARK_PATH,
        dtype={"label_id": str}
    )

    df = pd.read_csv(
        DATA_PATH,
        dtype={"label_id": str}
    )

    # Prepare chunks using existing implementation
    chunk_data = {
        size: pd.DataFrame(
            chunk_sections(df, size, overlap=OVERLAP)
        )
        for size in CHUNK_SIZES
    }

    validation_rows = []

    for _, row in benchmark.iterrows():

        source = df[
            (df["label_id"] == row["label_id"])
            & (df["section"] == row["relevant_section"])
        ]

        passage = normalize_text(
            row["supporting_passage"]
        )

        source_found = len(source) == 1

        evidence_found = (
            source_found
            and bool(passage)
            and passage in normalize_text(
                source.iloc[0]["text"]
            )
        )

        result = {
            "question_id": row["question_id"],
            "drug_name": row["drug_name"],
            "split": row["split"],
            "source_found": source_found,
            "evidence_found": evidence_found,
            "passage_word_count": len(passage.split())
        }

        for size, chunks in chunk_data.items():

            candidates = chunks[
                (chunks["label_id"] == row["label_id"])
                & (chunks["section"] == row["relevant_section"])
            ]

            matches = candidates["text"].apply(
                lambda text: (
                    bool(passage)
                    and passage in normalize_text(text)
                )
            )

            result[f"chunk_{size}_contains_evidence"] = (
                bool(matches.any())
            )

        validation_rows.append(result)

    results = pd.DataFrame(validation_rows)

    OUTPUT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    results.to_csv(OUTPUT_PATH, index=False)

    print("\nFINAL BENCHMARK VALIDATION")
    print("-" * 45)

    print("Total questions:", len(results))

    print(
        "Valid source records:",
        results["source_found"].sum()
    )

    print(
        "Valid supporting passages:",
        results["evidence_found"].sum()
    )

    print("\nEVIDENCE COVERAGE BY CHUNK SIZE")

    for size in CHUNK_SIZES:

        column = f"chunk_{size}_contains_evidence"

        count = results[column].sum()

        print(
            f"{size} words: "
            f"{count}/{len(results)}"
        )

    failed = results[
        ~results["source_found"]
        | ~results["evidence_found"]
    ]

    print("\nFailed evidence checks:", len(failed))

    if not failed.empty:
        print(failed.to_string(index=False))

    print("\nValidation report saved:")
    print(OUTPUT_PATH)

    print(
        "\nManual verification status "
        "has not been changed."
    )


if __name__ == "__main__":
    main()