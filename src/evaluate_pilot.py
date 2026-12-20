"""Evaluate retrieval against manually verified label/section relevance."""
import argparse
import time
from pathlib import Path
import pandas as pd
from .chunking import chunk_sections
from .retrieval import Retriever

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--method', choices=['tfidf', 'semantic', 'both'], default='tfidf')
    args = p.parse_args()
    data = pd.read_csv('data/processed/fda_sections.csv', dtype={'label_id': str})
    benchmark = pd.read_csv('data/benchmark_questions.csv', dtype={'label_id': str})
    verified = benchmark[benchmark.verified.fillna('').astype(str).str.upper().eq('YES')].copy()
    if verified.empty:
        raise SystemExit('No verified questions. Manually check questions and mark verified=YES first.')
    if verified.question_id.duplicated().any():
        raise SystemExit('Benchmark question_id values must be unique.')
    available = set(zip(data.label_id, data.section))
    for row in verified.itertuples(index=False):
        if (row.label_id, row.relevant_section) not in available:
            raise SystemExit(f'Benchmark {row.question_id} has an unknown label_id/section pair')
    methods = ['tfidf', 'semantic'] if args.method == 'both' else [args.method]
    trials = []
    for size in [250, 500, 1000]:
        chunks = chunk_sections(data, size, overlap=min(30, size - 1))
        for method in methods:
            print(f'Indexing {len(chunks)} chunks; size={size}, method={method}')
            retriever = Retriever(chunks, method)
            for q in verified.itertuples(index=False):
                t0 = time.perf_counter()
                found = retriever.search(str(q.question), k=10)
                latency_ms = (time.perf_counter() - t0) * 1000
                relevance = [int(x['label_id'] == q.label_id and x['section'] == q.relevant_section) for x in found]
                for k in [3, 5, 10]:
                    ranks = [i + 1 for i, is_rel in enumerate(relevance[:k]) if is_rel]
                    trials.append({'question_id': q.question_id, 'chunk_size': size, 'method': method,
                                   'top_k': k, 'hit_at_k': int(bool(ranks)),
                                   'recall_at_k_proxy': int(bool(ranks)),
                                   'precision_at_k_proxy': sum(relevance[:k]) / min(k, len(found)) if found else 0,
                                   'mrr_at_k': 1 / ranks[0] if ranks else 0,
                                   'latency_ms_top10_query': latency_ms})
    out = Path('outputs/results')
    out.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(trials)
    results.to_csv(out / 'retrieval_trials.csv', index=False)
    summary = results.groupby(['method', 'chunk_size', 'top_k'], as_index=False).agg(
        hit_rate=('hit_at_k', 'mean'), recall_proxy=('recall_at_k_proxy', 'mean'),
        precision_proxy=('precision_at_k_proxy', 'mean'), mrr=('mrr_at_k', 'mean'),
        mean_latency_ms=('latency_ms_top10_query', 'mean'))
    summary.to_csv(out / 'retrieval_summary.csv', index=False)
    print(summary.to_string(index=False))
    print('\nNOTE: Recall and precision here are section-level proxies, not passage-level ground truth.')
    print('Latency measures one Top-10 search shared across the K settings, not separate K-specific searches.')
