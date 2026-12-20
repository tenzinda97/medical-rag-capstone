"""Generate an editable question template; entries require human verification."""
from pathlib import Path
import pandas as pd

if __name__ == '__main__':
    df = pd.read_csv('data/processed/fda_sections.csv', dtype={'label_id': str})
    examples = []
    for idx, row in enumerate(df.head(15).itertuples(index=False), 1):
        section = row.section.replace('_', ' ')
        examples.append({'question_id': f'Q{idx:03d}',
                         'question': f'What does the {section} section say about {row.drug_name}?',
                         'label_id': row.label_id, 'relevant_section': row.section,
                         'verified': 'NO'})
    out = Path('data/benchmark_questions.csv')
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit(f'{out} exists; will not overwrite your questions')
    pd.DataFrame(examples, columns=['question_id', 'question', 'label_id', 'relevant_section', 'verified']).to_csv(out, index=False)
    print(f'Created {out}. These are unverified templates, not a valid evaluation benchmark.')
