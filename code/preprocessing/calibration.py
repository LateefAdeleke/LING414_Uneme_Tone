"""Identity, window and measurement utilities from Phase 2."""
import csv, hashlib
from pathlib import Path
from decimal import Decimal
import numpy as np
POINTS = (20, 35, 50, 65, 80)

ANNOTATIONS = ('word', 'tbu', 'trigger', 'underlying_tone', 'surface_tone', 'vowel_label')

def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f'No rows for {path}')
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('x', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: '' if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v for k,v in row.items()})

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()

def key(row):
    """Canonical microsecond key. Never assign IDs from row position."""
    rec = row.get('recording_id') or Path(row['file']).stem.removesuffix('_cleaned')
    return (rec, *(str(Decimal(str(row[f])).quantize(Decimal('.000001'))) for f in ('vowel_start','vowel_end')))

def registry_index(rows):
    index = {key(r):r for r in rows}
    if len(index) != len(rows) or len({r['vowel_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate boundary key or ID')
    return index

def attach_ids(rows, registry):
    """Join identities, requiring all original linguistic labels to agree."""
    index = registry_index(registry)
    result = []
    seen = set()
    for row in rows:
        k = key(row)
        if k in seen:
            raise ValueError('Duplicate input observation')
        seen.add(k)
        original = index[k]
        if any(row[f] != original[f] for f in ANNOTATIONS):
            raise ValueError('Annotation mismatch for '+original['vowel_id'])
        if row.get('vowel_id',original['vowel_id']) != original['vowel_id']:
            raise ValueError('ID mismatch')
        result.append({**row, 'vowel_id':original['vowel_id']})
    return result

def crop(wav,a,b,pad):
    if not np.isfinite([a,b,pad]).all() or a<0 or b<=a or b>wav.frames/wav.samplerate or pad<0:
        raise ValueError('Invalid crop boundaries')
    sr=wav.samplerate
    lo=max(0,int(np.floor((a-pad)*sr))); hi=min(wav.frames,int(np.ceil((b+pad)*sr)))
    wav.seek(lo)
    data=wav.read(hi-lo,dtype='float64',always_2d=True).mean(axis=1)
    return data,lo/sr,sr,lo,hi

def positive(x):
    x=float(x)
    return x if np.isfinite(x) and x>0 else np.nan

def difference(a,b):
    return 12*np.log2(b/a) if np.isfinite(a) and np.isfinite(b) and a>0 and b>0 else np.nan

import parselmouth
from parselmouth.praat import call
def read_tiers(path):
    """Independent Praat parser, not the old regular-expression parser."""
    grid = parselmouth.read(str(path))
    tiers = {}
    for t in range(1, call(grid, 'Get number of tiers')+1):
        # Eleven grids have literal trailing commas in linguistic tier names.
        # Alias names in memory only, matching the historical export convention.
        name = call(grid, 'Get tier name', t).strip().rstrip(',')
        if name in tiers: raise ValueError('Duplicate normalized tier name')
        tiers[name] = [(call(grid,'Get start time of interval',t,i),
                        call(grid,'Get end time of interval',t,i),
                        call(grid,'Get label of interval',t,i),i)
                       for i in range(1,call(grid,'Get number of intervals',t)+1)]
    return tiers

def overlap_label(tier,a,b):
    choices = [(min(b,y)-max(a,x),label,i) for x,y,label,i in tier
               if min(b,y)-max(a,x)>1e-5 and label.strip()]
    if not choices:
        return '', ''
    # Match historical max-overlap choice; refuse equal-best conflicting text.
    top = max(x[0] for x in choices)
    best = [x for x in choices if abs(x[0]-top)<1e-10]
    if len({x[1] for x in best})>1:
        raise ValueError('Ambiguous overlapping labels')
    return best[0][1].strip(), best[0][2]

