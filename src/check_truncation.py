from pathlib import Path

import pandas as pd
from sentence_transformers import SentenceTransformer

from src.chunking import chunk_sections


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data/processed/fda_sections.csv"

OUTPUT_PATH = (
    ROOT / "outputs/results/truncation_summary.csv"
)

CHUNK_SIZES = [250, 500, 1000]
OVERLAP = 30


def main():

    df = pd.read_csv(DATA_PATH)

    model = SentenceTransformer("all-MiniLM-L6-v2")

    tokenizer = model.tokenizer
    token_limit = model.max_seq_length

    results = []

    for size in CHUNK_SIZES:

        chunks = pd.DataFrame(
            chunk_sections(
                df,
                size,
                overlap=OVERLAP
            )
        )

        token_counts = []

        for text in chunks["text"]:

            tokens = tokenizer(
                str(text),
                truncation=False,
                add_special_tokens=True,
                verbose=False
            )["input_ids"]

            token_counts.append(len(tokens))

        counts = pd.Series(token_counts)

        truncated = counts > token_limit

        results.append({
            "chunk_size": size,
            "total_chunks": len(chunks),
            "average_tokens": counts.mean(),
            "maximum_tokens": counts.max(),
            "model_token_limit": token_limit,
            "truncated_chunks": int(truncated.sum()),
            "truncation_rate": truncated.mean() * 100
        })

    summary = pd.DataFrame(results)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    summary.to_csv(OUTPUT_PATH, index=False)

    print("\nSEMANTIC MODEL TRUNCATION CHECK")
    print("-" * 50)

    print("Model token limit:", token_limit)

    print("\n", summary.round(2).to_string(index=False))

    print("\nReport saved:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()