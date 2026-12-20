"""Validate benchmark structure; this cannot replace human evidence review."""
from pathlib import Path
import pandas as pd

def run():
    path = Path('data/benchmark_questions.csv')
    data = pd.read_csv('data/processed/fda_sections.csv', dtype={'label_id':str})
    b = pd.read_csv(path, dtype={'label_id':str}).fillna('')
    required = ['question_id','question','label_id','relevant_section','verified']
    missing = [c for c in required if c not in b.columns]
    if missing: raise SystemExit('Missing benchmark columns: '+', '.join(missing))
    errors = []
    known = set(zip(data.label_id, data.section))
    for row in b.itertuples(index=False):
        if not row.question_id or not row.question: errors.append(f'{row.question_id}: missing question ID or text')
        if (row.label_id,row.relevant_section) not in known: errors.append(f'{row.question_id}: source label/section not in dataset')
        if str(row.verified).upper() not in ('YES','NO'): errors.append(f'{row.question_id}: verified must be YES or NO')
    if b.question_id.duplicated().any(): errors.append('Duplicate question IDs')
    if b.question.duplicated().any(): errors.append('Duplicate question text')
    verified = b[b.verified.astype(str).str.upper().eq('YES')]
    print('Total questions:',len(b),'Manually verified:',len(verified),'Unverified:',len(b)-len(verified))
    if errors:
        print('VALIDATION FAILED:'); print('\n'.join(errors)); raise SystemExit(1)
    print('Structural checks passed. Human verification of evidence is still required.')
    if verified.empty: print('No verified questions: retrieval evaluation cannot yet run.')

if __name__ == '__main__': run()
