"""Extract five sections per FDA label and retain source identifiers."""
import argparse
import json
from pathlib import Path
import pandas as pd

SECTIONS = ['indications_and_usage', 'contraindications', 'warnings_and_cautions', 'adverse_reactions', 'drug_interactions']
COLUMNS = ['label_id', 'set_id', 'drug_name', 'section', 'text', 'word_count']

def prepare(input_path):
    raw = json.loads(Path(input_path).read_text(encoding='utf-8'))
    labels = raw['results'] if isinstance(raw, dict) else raw
    rows = []
    for label in labels:
        fda = label.get('openfda', {})
        names = fda.get('brand_name') or fda.get('generic_name') or ['Unknown']
        name = names[0] if isinstance(names, list) else str(names)
        label_id = str(label.get('id') or fda.get('spl_id', [''])[0])
        set_id = str(label.get('set_id') or '')
        for section in SECTIONS:
            value = label.get(section, [])
            text = ' '.join(str(x) for x in value) if isinstance(value, list) else str(value or '')
            text = ' '.join(text.split())
            if text:
                rows.append({'label_id': label_id, 'set_id': set_id, 'drug_name': name,
                             'section': section, 'text': text, 'word_count': len(text.split())})
    df = pd.DataFrame(rows, columns=COLUMNS)
    df = df.drop_duplicates(subset=['label_id', 'section'])
    return df

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', default='data/raw/fda_drug_labels.json')
    p.add_argument('--output', default='data/processed/fda_sections.csv')
    args = p.parse_args()
    df = prepare(args.input)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f'Saved {len(df)} sections from {df.label_id.nunique()} labels to {out}')
    print(df.section.value_counts().to_string() if len(df) else 'No sections found')
