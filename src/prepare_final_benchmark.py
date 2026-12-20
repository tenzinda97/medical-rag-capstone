from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data/processed/fda_sections.csv"

OUTPUT_PATH = ROOT / "data/benchmark_final.csv"

SOURCE_PATH = ROOT / "data/benchmark_source_text.csv"


SECTIONS = [
    "indications_and_usage",
    "contraindications",
    "warnings_and_cautions",
    "adverse_reactions",
    "drug_interactions"
]


DEVELOPMENT_DRUGS = [
    "Naproxen",
    "Mekinist",
    "Glimepiride",
    "Allopurinol",
    "Amlodipine Besylate",
    "Azithromycin",
    "Calcium Acetate",
    "ENTRESTO",
    "Duloxetine Delayed-Release",
    "Lamotrigine",
    "Leflunomide",
    "Lubiprostone",
    "Varenicline",
    "tamsulosin hydrochloride"
]


TEST_DRUGS = [
    "ATROPINE SULFATE",
    "LACOSAMIDE",
    "Olanzapine",
    "Oseltamivir Phosphate",
    "Lorbrena",
    "TRAMADOL HYDROCHLORIDE"
]


PREFERRED_LABELS = {
    "naproxen": "8c45ef1f-f708-485b-bc20-60aa87ce6289"
}


def main():

    # Prevent accidental overwriting
    if OUTPUT_PATH.exists() or SOURCE_PATH.exists():
        raise FileExistsError(
            "Benchmark files already exist. "
            "No files were overwritten."
        )

    df = pd.read_csv(
        DATA_PATH,
        dtype={"label_id": str, "set_id": str}
    )

    df["normalized_name"] = (
        df["drug_name"].str.strip().str.lower()
    )

    benchmark_rows = []
    source_rows = []

    question_number = 1

    groups = {
        "development": DEVELOPMENT_DRUGS,
        "test": TEST_DRUGS
    }

    for split, drug_names in groups.items():

        for drug in drug_names:

            normalized = drug.strip().lower()

            candidates = df[
                df["normalized_name"] == normalized
            ]

            if normalized in PREFERRED_LABELS:

                candidates = candidates[
                    candidates["label_id"]
                    == PREFERRED_LABELS[normalized]
                ]

            label_ids = candidates["label_id"].unique()

            if len(label_ids) != 1:
                raise ValueError(
                    f"Expected exactly one label for {drug}"
                )

            label_id = label_ids[0]

            for section in SECTIONS:

                selected = candidates[
                    candidates["section"] == section
                ]

                if len(selected) != 1:
                    raise ValueError(
                        f"Missing or duplicate section: "
                        f"{drug}, {section}"
                    )

                row = selected.iloc[0]

                question_id = f"F{question_number:03d}"

                benchmark_rows.append({
                    "question_id": question_id,
                    "question": "",
                    "drug_name": row["drug_name"],
                    "label_id": label_id,
                    "relevant_section": section,
                    "reference_answer": "",
                    "supporting_passage": "",
                    "split": split,
                    "verified": "NO"
                })

                source_rows.append({
                    "question_id": question_id,
                    "drug_name": row["drug_name"],
                    "label_id": label_id,
                    "section": section,
                    "split": split,
                    "word_count": row["word_count"],
                    "source_text": row["text"]
                })

                question_number += 1

    benchmark = pd.DataFrame(benchmark_rows)
    sources = pd.DataFrame(source_rows)

    # Structural validation
    assert len(benchmark) == 100
    assert benchmark["question_id"].is_unique

    assert benchmark["split"].value_counts().to_dict() == {
        "development": 70,
        "test": 30
    }

    assert (
        benchmark["relevant_section"]
        .value_counts()
        .eq(20)
        .all()
    )

    dev_names = set(
        benchmark.loc[
            benchmark["split"] == "development",
            "drug_name"
        ].str.strip().str.lower()
    )

    test_names = set(
        benchmark.loc[
            benchmark["split"] == "test",
            "drug_name"
        ].str.strip().str.lower()
    )

    assert dev_names.isdisjoint(test_names)

    benchmark.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    sources.to_csv(
        SOURCE_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nFINAL BENCHMARK PREPARATION")
    print("-" * 40)

    print("Total benchmark entries:", len(benchmark))

    print(
        "Unique drugs:",
        benchmark["drug_name"].nunique()
    )

    print("\nQuestions by split:")
    print(benchmark["split"].value_counts())

    print("\nQuestions by medical section:")
    print(benchmark["relevant_section"].value_counts())

    print("\nVerification status:")
    print(benchmark["verified"].value_counts())

    print("\nStructural checks passed.")
    print("\nFiles created:")
    print(OUTPUT_PATH)
    print(SOURCE_PATH)


if __name__ == "__main__":
    main()