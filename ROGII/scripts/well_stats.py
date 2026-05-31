import pandas as pd
from pathlib import Path

# Auto-detect data path
DATA_CANDIDATES = [
    Path('data'),
    Path(__file__).resolve().parent.parent / 'data',
]
DATA = next((p for p in DATA_CANDIDATES if p.exists() and (p / 'sample_submission.csv').exists()), None)
if DATA is None:
    raise FileNotFoundError('data/ not found. Place data in ROGII/data/')

TRAIN = DATA / 'train'
hw = pd.read_csv(TRAIN / '000d7d20__horizontal_well.csv')
tw = pd.read_csv(TRAIN / '000d7d20__typewell.csv')

print('=== Horizontal Well ===')
print(f'Rows: {len(hw)}')
print(f'MD range: {hw["MD"].min():.0f} ~ {hw["MD"].max():.0f} ft')
print(f'TVT range: {hw["TVT"].min():.2f} ~ {hw["TVT"].max():.2f} ft')
print(f'Z range:   {hw["Z"].min():.1f} ~ {hw["Z"].max():.1f} ft')
print(f'TVT_input known: {hw["TVT_input"].notna().sum()}')
print(f'GR missing: {hw["GR"].isna().sum()}')

eval_start = hw[hw['TVT_input'].isna()].iloc[0]
print(f'\nEval zone starts at:')
print(f'  MD={eval_start["MD"]:.0f}, TVT={eval_start["TVT"]:.2f}, Z={eval_start["Z"]:.1f}, GR=NaN')

last_known = hw[hw['TVT_input'].notna()].iloc[-1]
print(f'\nLast known TVT_input:')
print(f'  MD={last_known["MD"]:.0f}, TVT_input={last_known["TVT_input"]:.2f}, TVT={last_known["TVT"]:.2f}')

eval_end = hw.iloc[-1]
print(f'\nEnd of well (eval zone end):')
print(f'  MD={eval_end["MD"]:.0f}, TVT={eval_end["TVT"]:.2f}, Z={eval_end["Z"]:.1f}')

print(f'\n=== Typewell ===')
print(f'Rows: {len(tw)}')
print(f'TVT range: {tw["TVT"].min():.2f} ~ {tw["TVT"].max():.2f}')
print(f'GR range: {tw["GR"].min():.1f} ~ {tw["GR"].max():.1f} API')

print(f'\n=== Geological Formations (constants for this well) ===')
for col in ['ANCC','ASTNU','ASTNL','EGFDU','EGFDL','BUDA']:
    if col in hw.columns:
        print(f'  {col}: {hw[col].iloc[0]:.0f} ft')

print(f'\n=== Key Physical Insight ===')
mid_md = len(hw) // 2
mid_row = hw.iloc[mid_md]
print(f'At MD={mid_row["MD"]:.0f}:')
print(f'  Z (physical depth) = {mid_row["Z"]:.1f} ft')
print(f'  TVT (geological position) = {mid_row["TVT"]:.2f} ft')
print(f'  Offset = TVT - Z = {mid_row["TVT"] - mid_row["Z"]:.1f} ft')
print(f'  (This offset shows the geological layer is NOT flat - TVT != depth)')
