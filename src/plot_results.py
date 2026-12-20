"""Plot actual benchmark results, never illustrative or fabricated scores."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def run():
    src = Path('outputs/results/retrieval_summary.csv')
    if not src.exists(): raise SystemExit('Run verified retrieval experiments first. No results file found.')
    df = pd.read_csv(src)
    if not {'tfidf','semantic'}.issubset(set(df.method)):
        raise SystemExit('Both TF-IDF and semantic results are required for comparison.')
    target = df[df.top_k.eq(5)]
    table = target.pivot(index='chunk_size',columns='method',values='hit_rate')
    if table.empty: raise SystemExit('No Top-5 results found.')
    table.to_csv('outputs/results/tfidf_vs_semantic_hit_at_5.csv')
    ax = table.plot(kind='bar', figsize=(8,5), ylim=(0,1), title='Verified Benchmark: Hit Rate at 5')
    ax.set_ylabel('Section-level Hit Rate@5'); ax.set_xlabel('Chunk size (words)')
    plt.xticks(rotation=0); plt.tight_layout()
    out = Path('outputs/figures/tfidf_vs_semantic_hit_at_5.png'); plt.savefig(out,dpi=200); plt.close()
    print('Comparison table:\n',table.round(3).to_string()); print('Figure saved:',out)

if __name__ == '__main__': run()
