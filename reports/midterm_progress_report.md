# Medical RAG Capstone — Midterm Progress Report (Revised Draft)

**Title:** Evaluating Information Retrieval Strategies for a Medical RAG System Using Data Science and Machine Learning  
**Status:** Initial pilot completed; expanded dataset and retrieval comparison pending execution and benchmark verification.

## 1. Introduction and objective

Medical drug labels contain useful information about medication uses, contraindications, side effects, warnings, and interactions, but the information can be difficult to find in long documents. This capstone studies how accurately a search system retrieves relevant passages from FDA drug labels. The main research question is how keyword-based TF-IDF and semantic embeddings compare when documents are divided into 250-, 500-, or 1,000-word chunks and the system returns the top 3, 5, or 10 passages. The main research contribution is an evaluation of retrieval, not a claim that a chatbot gives clinically safe advice.

## 2. Data and reproducible workflow

I use the public openFDA Drug Label API to collect prescription drug-label records. A Python script downloads the original JSON. A preprocessing script extracts five sections: indications and usage, contraindications, warnings and cautions, adverse reactions, and drug interactions. Each extracted row retains a drug name, FDA label identifier, section name, text, and word count. I use Pandas for preprocessing and Matplotlib for charts. My workflow is organized as separate scripts so that the same analysis can be rerun after downloading additional records.

The **initial pilot** contained 10 drug-label records and 47 extracted section rows. The planned expanded analysis uses 50–100 records. **[Insert actual number of records, unique label IDs, section rows, download date, and duplicate/missing-data handling after running the expanded dataset.]**

## 3. Exploratory data analysis: findings to date

The 10-record pilot contained 10 indications-and-usage sections, 10 contraindications sections, 10 adverse-reactions sections, 9 drug-interactions sections, and 8 warnings-and-cautions sections. The pilot therefore contained 47 of 50 possible selected fields. A missing selected field does not prove the corresponding clinical information is absent; the information may appear under another field name.

Average word counts in the pilot were 1,364.70 for adverse reactions, 1,187.12 for warnings and cautions, 473.11 for drug interactions, 145.30 for indications and usage, and 58.10 for contraindications. Across all 47 rows, the mean was 626.30 words, the median 267, and the range 7–6,108. The much larger mean than median suggests a right-skewed distribution: a few long sections raise the average.

These findings matter for retrieval because a 6,108-word section requires more text chunks than a short section. They motivate comparing chunk sizes rather than assuming one setting works for every section. However, EDA alone does not establish which chunk size retrieves relevant passages most accurately.

**Figures to insert:** `section_availability.png`, `average_word_count.png`, `section_length_distribution.png`.  
**Expanded-data figures pending execution:** `missing_data_heatmap.png` and `chunk_count_comparison.png`.  
**[Replace or supplement the pilot statistics with the actual 50–100-record statistics after rerunning EDA.]**

## 4. Benchmark construction and verification

A fair retrieval experiment needs questions with known relevant evidence. The project provides a CSV template with a question ID, question text, expected FDA label ID, and expected section. The generated questions are examples only. Before evaluation, I must read the relevant FDA text, rewrite vague questions into realistic medical-information questions, confirm each label ID and section, and mark a question as verified only after checking its source. I will report how many questions were drafted, verified, revised, or excluded, and explain the verification process.

**[Add the real benchmark counts and two verified examples after review. Do not label generated examples as verified.]** The current scoring method checks whether the retrieved text comes from the correct label and section; it does not independently establish that the exact answer sentence was retrieved. For this reason, I will label section-level measures as proxies and discuss their limitations.

## 5. Retrieval methods (shortened)

The baseline uses TF-IDF with cosine similarity to rank text chunks by keyword overlap with a question. The comparison uses sentence embeddings (`all-MiniLM-L6-v2`) and cosine similarity to rank chunks by semantic similarity. I plan to test 250-, 500-, and 1,000-word chunks with 30-word overlap and Top-K values of 3, 5, and 10. Both methods will use the same document collection and verified questions.

## 6. Evaluation measures (shortened)

I will compare Hit Rate@K and Mean Reciprocal Rank (MRR), along with query latency. A hit means that at least one retrieved chunk matches the expected FDA label and section. This is a section-level proxy rather than a strict passage-level assessment. I will report how the results change with chunk size and Top-K. Query latency measures search time, not initial indexing or model download time.

## 7. Results and interpretation

**Completed:** the pilot collection, CSV preprocessing, three EDA charts, and descriptive statistics. The largest pilot section contained 6,108 words and the median section contained 267 words. This large variation provides a concrete reason to test chunking. The pilot also showed uneven availability of selected section fields, suggesting that data completeness should be checked before benchmarking.

**Not yet completed:** a verified question benchmark and a measured TF-IDF-versus-embeddings comparison. I therefore cannot claim that one retrieval method outperforms the other. After the experiments run, insert the actual results table `outputs/results/tfidf_vs_semantic_hit_at_5.csv` and figure `outputs/figures/tfidf_vs_semantic_hit_at_5.png` here. **[Add the observed Hit Rate@5, MRR, latency, sample size, and a short explanation of which method performed better and where.]**

## 8. Challenges and limitations

The first implementation required learning the FDA API structure, handling a malformed URL parameter, and correcting Python working-directory paths. A second challenge is that selected FDA fields are not consistently present across records. The pilot sample of 10 labels is too small to support broad conclusions about all drug labels. The retrieval benchmark also requires manual checking; using unverified generated questions could produce misleading scores. In addition, matching only a label and section may count a result as relevant even if it does not contain the exact answer passage. These are methodological limitations to address before the final report.

## 9. Remaining work and conclusion

I have established a repeatable pipeline for collecting, structuring, and exploring FDA label text. The pilot findings show strong differences in section length and some missing selected fields. The next steps are to run the same workflow on 50–100 labels, verify the benchmark questions against their source sections, run both retrieval methods on the same questions, and interpret the resulting metrics. If time allows, I will improve the relevance judgments from section-level to passage-level and demonstrate the retrieval results in Streamlit. The final conclusion will depend on measured comparisons rather than assumptions about which method is better.

## References

- U.S. Food and Drug Administration. *openFDA Drug Label API*. https://open.fda.gov/apis/drug/label/
- Reimers, N., and Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*.
- Salton, G., and Buckley, C. (1988). *Term-weighting approaches in automatic text retrieval*.
