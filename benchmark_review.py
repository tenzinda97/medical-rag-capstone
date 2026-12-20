from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent

DRAFT_PATH = ROOT / "data/benchmark_final_draft.csv"
REVIEW_PATH = ROOT / "data/benchmark_reviewed.csv"
SOURCE_PATH = ROOT / "data/benchmark_source_text.csv"


st.set_page_config(
    page_title="Medical RAG Benchmark Reviewer",
    page_icon="📋",
    layout="wide"
)


def normalize_text(text):
    return " ".join(str(text).split()).casefold()


# Load benchmark and preserve previous progress
if REVIEW_PATH.exists():
    df = pd.read_csv(
        REVIEW_PATH,
        dtype=str,
        keep_default_na=False
    )
else:
    df = pd.read_csv(
        DRAFT_PATH,
        dtype=str,
        keep_default_na=False
    )

if "review_status" not in df.columns:
    df["review_status"] = "Pending"

if "review_notes" not in df.columns:
    df["review_notes"] = ""


sources = pd.read_csv(
    SOURCE_PATH,
    dtype=str,
    keep_default_na=False
)


def save_progress():
    temporary_path = REVIEW_PATH.with_suffix(".tmp")
    df.to_csv(
        temporary_path,
        index=False,
        encoding="utf-8-sig"
    )
    temporary_path.replace(REVIEW_PATH)


# Header
st.title("Medical RAG — Benchmark Reviewer")

st.caption(
    "FDA Drug Labels | Final Benchmark Verification"
)

total = len(df)

approved = (df["review_status"] == "Approved").sum()
rejected = (df["review_status"] == "Rejected").sum()
pending = (df["review_status"] == "Pending").sum()


# Progress metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Questions", total)
col2.metric("Approved", int(approved))
col3.metric("Pending", int(pending))
col4.metric("Rejected", int(rejected))

st.progress(float((approved + rejected) / total))

st.divider()


# Sidebar filters
st.sidebar.header("Review Options")

split_filter = st.sidebar.selectbox(
    "Dataset Group",
    ["All", "development", "test"]
)

status_filter = st.sidebar.selectbox(
    "Review Status",
    ["Pending", "All", "Approved", "Rejected"]
)

filtered = df.copy()

if split_filter != "All":
    filtered = filtered[
        filtered["split"] == split_filter
    ]

if status_filter != "All":
    filtered = filtered[
        filtered["review_status"] == status_filter
    ]


# Question selection
if filtered.empty:
    st.success("No questions match the selected filters.")
    st.stop()

selected_id = st.sidebar.selectbox(
    "Select Question",
    filtered["question_id"].tolist()
)

idx = df.index[
    df["question_id"] == selected_id
][0]

row = df.loc[idx]

st.subheader(
    f"{row['question_id']} — {row['drug_name']}"
)

st.caption(
    f"Section: {row['relevant_section']} | "
    f"Group: {row['split']} | "
    f"Status: {row['review_status']}"
)


# Editable question and answer
question = st.text_area(
    "Medical Question",
    value=row["question"],
    height=100,
    key=f"question_{selected_id}"
)

answer = st.text_area(
    "Reference Answer",
    value=row["reference_answer"],
    height=130,
    key=f"answer_{selected_id}"
)

passage = st.text_area(
    "Exact Supporting Passage",
    value=row["supporting_passage"],
    height=200,
    key=f"passage_{selected_id}"
)


# Display original FDA text
source = sources[
    (sources["question_id"] == selected_id)
    & (sources["label_id"] == row["label_id"])
    & (sources["section"] == row["relevant_section"])
]

source_text = (
    source.iloc[0]["source_text"]
    if len(source) == 1 else ""
)

with st.expander("View Original FDA Source Text"):
    st.write(source_text)


# Automatic evidence check
evidence_valid = (
    len(source) == 1
    and bool(passage.strip())
    and normalize_text(passage)
    in normalize_text(source_text)
)

if evidence_valid:
    st.success(
        "Supporting passage matches the FDA source."
    )
else:
    st.error(
        "Supporting passage is missing or does not "
        "match the FDA source."
    )


# Manual verification checklist
st.subheader("Manual Verification")

check1 = st.checkbox(
    "The question is clear and medically meaningful.",
    key=f"check1_{selected_id}"
)

check2 = st.checkbox(
    "The reference answer correctly answers the question.",
    key=f"check2_{selected_id}"
)

check3 = st.checkbox(
    "The supporting passage fully supports the answer.",
    key=f"check3_{selected_id}"
)

notes = st.text_area(
    "Review Notes (Optional)",
    value=row["review_notes"],
    key=f"notes_{selected_id}"
)

can_approve = (
    check1 and check2 and check3
    and evidence_valid
    and bool(question.strip())
    and bool(answer.strip())
)


def update_question(status):

    df.loc[idx, "question"] = question.strip()
    df.loc[idx, "reference_answer"] = answer.strip()
    df.loc[idx, "supporting_passage"] = passage.strip()
    df.loc[idx, "review_notes"] = notes.strip()
    df.loc[idx, "review_status"] = status

    df.loc[idx, "verified"] = (
        "YES" if status == "Approved" else "NO"
    )

    save_progress()


# Review actions
col1, col2, col3 = st.columns(3)

with col1:
    if st.button(
        "Approve Question",
        type="primary",
        disabled=not can_approve
    ):
        update_question("Approved")
        st.rerun()

with col2:
    if st.button("Save Edits"):
        update_question("Pending")
        st.rerun()

with col3:
    if st.button("Reject Question"):
        update_question("Rejected")
        st.rerun()


st.divider()

st.caption(
    "Review progress is saved automatically to "
    "data/benchmark_reviewed.csv."
)

st.download_button(
    "Download Current Reviewed Benchmark",
    data=df.to_csv(index=False).encode("utf-8-sig"),
    file_name="benchmark_reviewed.csv",
    mime="text/csv"
)