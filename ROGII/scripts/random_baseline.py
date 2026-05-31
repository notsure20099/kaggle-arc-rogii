"""Local test: generate random submission.csv using local data. For reference only."""
import pandas as pd
import numpy as np
from pathlib import Path

DATA_CANDIDATES = [
    Path('data'),
    Path(__file__).resolve().parent.parent / 'data',
]
DATA = next((p for p in DATA_CANDIDATES if p.exists() and (p / 'sample_submission.csv').exists()), None)
if DATA is None:
    raise FileNotFoundError('data/ not found. Place data in ROGII/data/')

ss = pd.read_csv(DATA / 'sample_submission.csv')
np.random.seed(42)
ss['tvt'] = np.random.uniform(low=10500, high=12500, size=len(ss)).round(4)

output_path = Path(__file__).resolve().parent.parent / 'submission.csv'
ss.to_csv(output_path, index=False)
print(f'submission.csv saved: {ss.shape[0]:,} rows')
print(f'TVT range: {ss["tvt"].min():.1f} ~ {ss["tvt"].max():.1f}')
print(f'NOTE: This is random baseline - not for real submission.')
