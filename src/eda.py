"""EDA charts and tables, including missing sections and chunk counts."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from .chunking import chunk_sections
from .prepare_data import SECTIONS


def run():
    df = pd.read_csv('data/processed/fda_sections.csv', dtype={'label_id': str})
    if df.empty:
        raise SystemExit('No sections found. Run data collection and preprocessing first.')
    out = Path('outputs/figures'); out.mkdir(parents=True, exist_ok=True)
    results = Path('outputs/results'); results.mkdir(parents=True, exist_ok=True)
    counts = df.section.value_counts().reindex(SECTIONS, fill_value=0)
    ax = counts.plot(kind='bar', figsize=(10, 5), title='FDA Label Section Availability')
    ax.set_ylabel('Number of label records'); plt.tight_layout(); plt.savefig(out/'section_availability.png', dpi=200); plt.close()
    ax = df.groupby('section').word_count.mean().sort_values().plot(kind='barh', figsize=(10, 5), title='Average Word Count by Section')
    ax.set_xlabel('Average words'); plt.tight_layout(); plt.savefig(out/'average_word_count.png', dpi=200); plt.close()
    ax = df.word_count.plot(kind='hist', bins=15, edgecolor='black', figsize=(10, 5), title='Distribution of Section Lengths')
    ax.set_xlabel('Words per section'); plt.tight_layout(); plt.savefig(out/'section_length_distribution.png', dpi=200); plt.close()
    # Every label must appear, even if it has no selected section.
    # The raw file is used to retain labels with zero extracted sections.
    import json
    raw_path = Path('data/raw/fda_drug_labels.json')
    if raw_path.exists():
        raw = json.loads(raw_path.read_text(encoding='utf-8'))
        labels = raw['results'] if isinstance(raw, dict) else raw
        ids = [str(x.get('id') or (x.get('openfda', {}).get('spl_id') or [''])[0]) for x in labels]
    else:
        ids = df.label_id.drop_duplicates().tolist()
    presence = (df.assign(present=1).pivot_table(index='label_id', columns='section', values='present', aggfunc='max')
                .reindex(index=ids, columns=SECTIONS).fillna(0).astype(int))
    presence.to_csv(results/'section_presence_matrix.csv')
    fig, ax = plt.subplots(figsize=(10, max(5, len(presence)*0.17)))
    ax.imshow(presence.values, aspect='auto', cmap='Greys', vmin=0, vmax=1)
    ax.set_xticks(range(len(SECTIONS)), [s.replace('_',' ') for s in SECTIONS], rotation=35, ha='right')
    ax.set_yticks(range(len(presence)), [f'Label {i+1}' for i in range(len(presence))], fontsize=7)
    ax.set_title('FDA Section Availability (dark = present)')
    fig.tight_layout(); fig.savefig(out/'missing_data_heatmap.png', dpi=200); plt.close(fig)
    chunk_rows = []
    for size in (250, 500, 1000):
        chunks = chunk_sections(df, size, overlap=30)
        chunk_rows.append({'chunk_size': size, 'number_of_chunks': len(chunks), 'number_of_labels': len(set(c['label_id'] for c in chunks))})
    chunk_df = pd.DataFrame(chunk_rows); chunk_df.to_csv(results/'chunk_counts.csv', index=False)
    ax = chunk_df.plot.bar(x='chunk_size', y='number_of_chunks', legend=False, figsize=(7,4), title='Number of Text Chunks by Chunk Size')
    ax.set_xlabel('Chunk size (words)'); ax.set_ylabel('Number of chunks'); plt.tight_layout(); plt.savefig(out/'chunk_count_comparison.png', dpi=200); plt.close()
    print('Unique labels:', len(set(ids)), 'Sections:', len(df))
    print('Section counts:\n', counts.to_string())
    print('Word counts:\n', df.word_count.describe().round(2).to_string())
    print('Chunk counts:\n', chunk_df.to_string(index=False))
    print('Charts saved to', out)

if __name__ == '__main__':
    run()
