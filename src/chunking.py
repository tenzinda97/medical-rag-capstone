"""Chunk FDA sections using fixed word counts and overlap."""

def chunk_sections(df, chunk_size=250, overlap=30):
    if chunk_size < 1 or not 0 <= overlap < chunk_size:
        raise ValueError('Require chunk_size > overlap >= 0')
    chunks = []
    step = chunk_size - overlap
    for row in df.itertuples(index=False):
        words = str(row.text).split()
        for start in range(0, len(words), step):
            segment = words[start:start + chunk_size]
            if not segment:
                continue
            chunks.append({'label_id': str(row.label_id), 'drug_name': str(row.drug_name),
                           'section': str(row.section), 'chunk_id': f'{row.label_id}:{row.section}:{start}',
                           'text': ' '.join(segment), 'word_count': len(segment)})
            if start + chunk_size >= len(words):
                break
    return chunks
