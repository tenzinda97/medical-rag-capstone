# Medical Retrieval-Augmented Generation System

## Comparative Analysis of TF-IDF and Semantic Retrieval Using FDA Drug Labels

**Author:** Tenzin Dakar  
**University:** CUNY School of Professional Studies  
**Program:** Master of Science in Data Science  
**Year:** 2026

## 1. Project Overview

This capstone project evaluates the effectiveness
and computational efficiency of TF-IDF and semantic
retrieval using FDA drug labels obtained through
the openFDA API.

The project focuses on the retrieval component of
a Retrieval-Augmented Generation (RAG) architecture.

## 2. Research Question

How do chunk size, retrieval method, and Top-K
affect the effectiveness and computational efficiency
of medical evidence retrieval from FDA drug labels?

## 3. Research Objectives

- Collect and preprocess FDA drug-label data.
- Conduct exploratory data analysis.
- Develop a manually reviewed medical question benchmark.
- Compare TF-IDF and semantic retrieval.
- Evaluate the effects of chunk size and Top-K.
- Conduct statistical comparisons.
- Develop an interactive evidence retrieval prototype.
- Provide a reproducible research report using Quarto.

## 4. Dataset

Source: https://open.fda.gov/apis/drug/label/

The final dataset contains:

| Dataset characteristic | Value |
|---|---:|
| FDA label records | 50 |
| Medical sections | 229 |
| Total words | 150,074 |
| Missing section combinations | 21 |
| Manually approved benchmark questions | 100 |
| Benchmark drugs | 20 |
| Development questions | 70 |
| Held-out test questions | 30 |

The five medical section categories are:

- Indications and usage
- Contraindications
- Adverse reactions
- Drug interactions
- Warnings and cautions

## 5. Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Sentence Transformers
- PyTorch
- SciPy
- Streamlit
- Jupyter
- Quarto
- Visual Studio Code

## 6. Experimental Design

Retrieval methods:

- TF-IDF
- Semantic retrieval using all-MiniLM-L6-v2

Chunk sizes:

- 250 words
- 500 words
- 1,000 words

Chunk overlap: 30 words.

Top-K values:

- K = 3
- K = 5
- K = 10

Evaluation metrics:

- Hit Rate
- Recall
- Precision
- Mean Reciprocal Rank (MRR)
- Query latency

The benchmark was divided into development and
held-out test groups at the drug level.

The final configuration of 1,000-word chunks and
Top-K = 10 was selected using development results
before held-out testing.

## 7. Final Results

Held-out test results using 30 benchmark questions:

| Metric | TF-IDF | Semantic |
|---|---:|---:|
| Evidence Hit@10 | 0.9667 | 0.9667 |
| Evidence Recall@10 | 0.9667 | 0.9667 |
| Evidence Precision@10 | 0.1000 | 0.1000 |
| Evidence MRR | 0.7368 | 0.7975 |
| Mean latency (ms) | 1.2454 | 4.5918 |

Both methods successfully retrieved the designated
supporting evidence for 29 out of 30 held-out
questions.

Semantic retrieval achieved higher descriptive
ranking performance, while TF-IDF demonstrated
lower query latency.

The evidence hit-rate and MRR differences were
not statistically significant. The latency
difference was significant before, but not after,
correction for multiple comparisons.

## 8. Project Structure

```text
medical_rag_project/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── benchmark_questions.csv
│   ├── benchmark_final.csv
│   ├── benchmark_final_draft.csv
│   ├── benchmark_source_text.csv
│   └── benchmark_reviewed.csv
├── outputs/
│   ├── figures/
│   └── results/
├── src/
│   ├── collect_data.py
│   ├── prepare_data.py
│   ├── eda.py
│   ├── chunking.py
│   ├── retrieval.py
│   ├── evaluate.py
│   ├── evaluate_pilot.py
│   ├── validate_final_benchmark.py
│   ├── check_data_leakage.py
│   ├── check_truncation.py
│   └── statistical_analysis.py
├── tests/
├── app.py
├── benchmark_review.py
├── final_report.qmd
├── final_report.html
├── styles.css
├── requirements.txt
└── README.md
```

## 9. Environment Setup

The project was developed using Python 3.14
and Quarto on Windows.

Create a virtual environment:

```powershell
py -3.14 -m venv .venv
```

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Quarto must also be installed separately:

https://quarto.org/

The semantic embedding model requires an internet
connection for its initial download.

## 10. Reproducing the Research

Run all commands from the project root directory.

### Data Collection

The original collected FDA dataset is preserved in:

```text
data/raw/fda_drug_labels.json
```

To reproduce the original research, use the
included data snapshot rather than downloading
a new collection.

A new collection can optionally be downloaded using:

```powershell
python -m src.collect_data --limit 50
```

A new API download may return different records
and should not replace the original research data.

### Data Preprocessing

```powershell
python -m src.prepare_data
```

### Exploratory Data Analysis

```powershell
python -m src.eda
```

### Benchmark Validation

The completed benchmark is stored in:

```text
data/benchmark_reviewed.csv
```

Validate the benchmark:

```powershell
python -m src.validate_final_benchmark
```

### Data Leakage Screening

```powershell
python -m src.check_data_leakage
```

### Embedding Truncation Analysis

```powershell
python -m src.check_truncation
```

### Development Experiments

```powershell
python -m src.evaluate --method both --split development
```

### Held-Out Test Experiments

```powershell
python -m src.evaluate --method both --split test --chunk-size 1000 --top-k 10
```

### Statistical Analysis

```powershell
python -m src.statistical_analysis
```

Experimental results are stored in:

```text
outputs/results/
```

Query latency may vary depending on hardware,
software versions, and system workload.

## 11. Streamlit Application

Launch the evidence retrieval demonstration:

```powershell
python -m streamlit run app.py
```

Open:

http://localhost:8501

The application supports:

- Medical question input.
- TF-IDF and semantic retrieval.
- Configurable chunk sizes.
- Configurable Top-K values.
- Ranked FDA source passages.
- Similarity scores.
- FDA label and chunk identifiers.

The application does not generate medical answers.

## 12. Final Research Report

The final report was developed using Quarto.

View the completed report:

```powershell
Start-Process final_report.html
```

To regenerate the report from the included data
and experimental results:

```powershell
quarto render final_report.qmd
```

The report contains 22 executable Python cells,
14 tables, and 9 figures.

The HTML report includes embedded visualizations
for convenient distribution.

## 13. Research Limitations

- Limited FDA dataset size and coverage.
- Small held-out benchmark.
- No independent clinical validation.
- Semantic embedding input truncation.
- Limited ground truth passage annotations.
- Potential similarity between standardized labels.
- Exploratory statistical comparisons.
- No automated answer generation evaluation.

## 14. Future Work

- Expand the FDA drug-label dataset.
- Obtain independent medical expert review.
- Investigate hybrid retrieval.
- Evaluate token-based chunking.
- Explore longer-context embedding models.
- Integrate large language model answer generation.
- Evaluate generated answer factual accuracy.

## 15. Disclaimer

This project is intended for academic research
and educational purposes only.

It is not a clinical decision support system and
should not be used as a substitute for professional
medical advice.