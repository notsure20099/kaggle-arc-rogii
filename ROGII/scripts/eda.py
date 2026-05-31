# ROGII Wellbore Geology Prediction - Training Set EDA
# Run from project root: python scripts/eda.py
# Or run on Kaggle Notebook by copying cell content

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm.auto import tqdm
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# Auto-detect data path
DATA_CANDIDATES = [
    Path('data'),
    Path(__file__).resolve().parent.parent / 'data',
]
DATA = next((p for p in DATA_CANDIDATES if p.exists() and (p / 'sample_submission.csv').exists()), None)
if DATA is None:
    raise FileNotFoundError('data/ directory not found. Place data in ROGII/data/')

TRAIN = DATA / 'train'
TEST = DATA / 'test'
OUTPUT = Path(__file__).resolve().parent.parent

print('=' * 70)
print('ROGII Wellbore Geology Prediction - Training Set EDA')
print(f'Data root: {DATA}')
print('=' * 70)

# ============================================================
# Section 1: Data Overview
# ============================================================
hw_files = sorted(TRAIN.glob('*__horizontal_well.csv'))
tw_files = sorted(TRAIN.glob('*__typewell.csv'))
png_files = sorted(TRAIN.glob('*.png'))
train_wells = sorted(set(f.stem.split('__')[0] for f in hw_files))

ss = pd.read_csv(DATA / 'sample_submission.csv')
ss['well_id'] = ss['id'].str.extract(r'(.+)_\d+')

print(f'  Training wells:           {len(train_wells)}')
print(f'  horizontal_well.csv:      {len(hw_files)}')
print(f'  typewell.csv:             {len(tw_files)}')
print(f'  PNG files:                {len(png_files)}')
print(f'  sample_submission rows:   {len(ss):,}')
print(f'  sample wells:             {ss["well_id"].nunique()}')

# ============================================================
# Section 2: Per-Well Metadata
# ============================================================
meta = []
for hw_path in tqdm(hw_files, desc='Scanning wells'):
    wid = hw_path.stem.split('__')[0]
    df = pd.read_csv(hw_path, low_memory=False)

    tvt = df['TVT'].dropna()
    tvt_input = df['TVT_input'].dropna()
    eval_zone = df['TVT_input'].isna().sum()
    gr = df['GR'].dropna()

    meta.append({
        'well_id': wid,
        'n_rows': len(df),
        'n_eval_zone': eval_zone,
        'n_gr_missing': df['GR'].isna().sum(),
        'tvt_min': tvt.min(),
        'tvt_max': tvt.max(),
        'tvt_range': tvt.max() - tvt.min(),
        'GR_mean': gr.mean(),
        'GR_std': gr.std(),
        'MD_min': df['MD'].min(),
        'MD_max': df['MD'].max(),
        'Z_min': df['Z'].min(),
        'Z_max': df['Z'].max(),
    })

meta_df = pd.DataFrame(meta).set_index('well_id')

print(f'\n  Total wells: {len(meta_df)}')
print(f'  Global TVT range:    {meta_df["tvt_min"].min():.0f} ~ {meta_df["tvt_max"].max():.0f} ft')
print(f'  Avg TVT span:        {meta_df["tvt_range"].mean():.0f} +/- {meta_df["tvt_range"].std():.0f} ft')
print(f'  Avg rows per well:   {meta_df["n_rows"].mean():.0f}')
print(f'  Eval zone rows:      {meta_df["n_eval_zone"].sum():,} ({meta_df["n_eval_zone"].sum()/meta_df["n_rows"].sum()*100:.1f}%)')
print(f'  GR missing rate:     {meta_df["n_gr_missing"].sum()/meta_df["n_rows"].sum()*100:.1f}%')
print(f'  Wells with GR miss:  {(meta_df["n_gr_missing"] > 0).sum()}/{len(meta_df)}')

# ============================================================
# Section 3: TVT Distribution
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

ax = axes[0]
ax.hist(meta_df['tvt_min'].dropna(), bins=50, alpha=0.6, label='min TVT', color='steelblue')
ax.hist(meta_df['tvt_max'].dropna(), bins=50, alpha=0.6, label='max TVT', color='darkorange')
ax.set_xlabel('TVT (ft)'); ax.set_title('TVT Range per Well'); ax.legend()

ax = axes[1]
ax.hist(meta_df['tvt_range'].dropna(), bins=50, color='seagreen', edgecolor='white')
ax.set_xlabel('TVT Span (ft)'); ax.set_title('Per-Well TVT Span')
ax.axvline(meta_df['tvt_range'].median(), color='red', linestyle='--',
           label=f'Median={meta_df["tvt_range"].median():.0f}ft'); ax.legend()

ax = axes[2]
ax.hist(meta_df['n_eval_zone'], bins=50, color='indianred', edgecolor='white')
ax.set_xlabel('Eval Zone Rows'); ax.set_title('Eval Zone Size per Well')
ax.axvline(meta_df['n_eval_zone'].median(), color='red', linestyle='--',
           label=f'Median={meta_df["n_eval_zone"].median():.0f}'); ax.legend()

plt.tight_layout(); plt.savefig(OUTPUT / 'eda_tvt_distribution.png', dpi=150); plt.close()
print('  -> Saved: eda_tvt_distribution.png')

# ============================================================
# Section 4: GR & Row Distribution
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

ax = axes[0]
ax.hist(meta_df['GR_mean'].dropna(), bins=50, color='purple', edgecolor='white', alpha=0.7)
ax.set_xlabel('Mean GR (API)'); ax.set_title('Per-Well Mean GR')

ax = axes[1]
ax.hist(meta_df['GR_std'].dropna(), bins=50, color='teal', edgecolor='white', alpha=0.7)
ax.set_xlabel('GR Std (API)'); ax.set_title('Per-Well GR Variability')

ax = axes[2]
ax.hist(meta_df['n_rows'], bins=50, color='slategray', edgecolor='white', alpha=0.7)
ax.set_xlabel('Row Count'); ax.set_title(f'Rows Per Well (Median={meta_df["n_rows"].median():.0f})')
ax.axvline(meta_df['n_rows'].median(), color='red', linestyle='--')

plt.tight_layout(); plt.savefig(OUTPUT / 'eda_gr_row_distribution.png', dpi=150); plt.close()
print('  -> Saved: eda_gr_row_distribution.png')

# ============================================================
# Section 5: Single Well Deep Dive
# ============================================================
sample_well_id = train_wells[0]
hw = pd.read_csv(TRAIN / f'{sample_well_id}__horizontal_well.csv')
tw = pd.read_csv(TRAIN / f'{sample_well_id}__typewell.csv')

print(f'\n  Sample well: {sample_well_id}')
print(f'  horizontal_well: {hw.shape[0]} rows x {hw.shape[1]} cols')
print(f'  TVT_input known: {hw["TVT_input"].notna().sum()}, TVT known: {hw["TVT"].notna().sum()}')
print(f'  GR missing: {hw["GR"].isna().sum()}/{len(hw)}')
print(f'  typewell: {tw.shape[0]} rows, Geology: {tw["Geology"].nunique()} categories')

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
known_hw = hw[hw['TVT'].notna()]
eval_zone = hw[hw['TVT_input'].isna()]

ax = axes[0][0]
ax.plot(known_hw['MD'], known_hw['TVT'], 'b-', linewidth=1.2, alpha=0.8, label='TVT')
if len(eval_zone) > 0:
    ax.axvspan(eval_zone['MD'].min(), eval_zone['MD'].max(), alpha=0.15, color='red',
               label=f'Eval Zone ({len(eval_zone)} rows)')
ax.set_xlabel('MD (ft)'); ax.set_ylabel('TVT (ft)')
ax.set_title(f'{sample_well_id} - TVT Along Well Path'); ax.legend(); ax.invert_yaxis()

ax = axes[0][1]
gr_known = hw[hw['GR'].notna()]
ax.plot(gr_known['TVT'], gr_known['GR'], 'g-', linewidth=0.8, alpha=0.8)
ax.set_xlabel('TVT (ft)'); ax.set_ylabel('GR (API)')
ax.set_title(f'{sample_well_id} - GR vs TVT')

ax = axes[1][0]
ax.plot(hw['MD'], hw['Z'], 'k-', linewidth=1, alpha=0.7)
ax.set_xlabel('MD (ft)'); ax.set_ylabel('Z (ft)')
ax.set_title(f'{sample_well_id} - Well Trajectory (Z vs MD)'); ax.invert_yaxis()

ax = axes[1][1]
ax.plot(tw['TVT'], tw['GR'], 'brown', linewidth=0.8, alpha=0.8)
ax.set_xlabel('TVT (ft)'); ax.set_ylabel('GR (API)')
ax.set_title(f'{sample_well_id} - Typewell GR Signature')

plt.tight_layout(); plt.savefig(OUTPUT / 'eda_single_well.png', dpi=150); plt.close()
print('  -> Saved: eda_single_well.png')

print('\nEDA complete!')
