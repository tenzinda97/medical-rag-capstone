"""Download FDA prescription drug label records as raw JSON."""
import argparse
import json
import time
from pathlib import Path
import requests

URL = 'https://api.fda.gov/drug/label.json'
QUERY = 'openfda.product_type.exact:"HUMAN PRESCRIPTION DRUG"'

def collect(limit=50):
    results = []
    session = requests.Session()
    for skip in range(0, limit, 100):
        batch_size = min(100, limit - skip)
        for attempt in range(3):
            try:
                r = session.get(URL, params={'search': QUERY, 'limit': batch_size, 'skip': skip}, timeout=60)
                r.raise_for_status()
                batch = r.json()['results']
                results.extend(batch)
                break
            except (requests.RequestException, KeyError, ValueError) as exc:
                if attempt == 2:
                    raise RuntimeError(f'FDA download failed at skip={skip}') from exc
                time.sleep(2 ** attempt)
        time.sleep(0.5)
    return results

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--limit', type=int, default=50)
    p.add_argument('--output', default='data/raw/fda_drug_labels.json')
    args = p.parse_args()
    if not 1 <= args.limit <= 1000:
        p.error('--limit must be between 1 and 1000')
    records = collect(args.limit)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'results': records}, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Saved {len(records)} label records to {path}')
