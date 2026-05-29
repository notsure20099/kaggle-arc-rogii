# ROGII Wellbore Geology Prediction — 探索性数据分析 (EDA)
# 可直接复制每个 # %% cell 到 Kaggle Notebook 中逐段运行

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path
from tqdm.auto import tqdm
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# Cell 1: 环境 & 路径设置
# ============================================================

DATA = Path('/kaggle/input/competitions/rogii-wellbore-geology-prediction')
TRAIN = DATA / 'train'
TEST  = DATA / 'test'

print(f'数据根目录: {DATA}')
print(f'训练集: {TRAIN}')
print(f'测试集 (示例): {TEST}')

# ============================================================
# Cell 2: 文件统计
# ============================================================

hw_files = sorted(TRAIN.glob('*__horizontal_well.csv'))
tw_files = sorted(TRAIN.glob('*__typewell.csv'))
png_files = sorted(TRAIN.glob('*.png'))

train_wells = sorted(set(f.stem.split('__')[0] for f in hw_files))
test_wells  = sorted(set(f.stem.split('__')[0] for f in TEST.glob('*__horizontal_well.csv')))

ss = pd.read_csv(DATA / 'sample_submission.csv')

print(f'训练井数:         {len(train_wells)}')
print(f'测试示例井数:     {len(test_wells)}')
print(f'  horizontal_well: {len(hw_files)}')
print(f'  typewell:        {len(tw_files)}')
print(f'  PNG 图:          {len(png_files)}')
print(f'sample_submission: {len(ss):,} 行')
print(f'sample 涉及井数:   {ss["id"].str.extract(r"(.+)_\d+", expand=False).nunique()}')

# ============================================================
# Cell 3: 读取所有训练井元信息（TVT 范围、井深、行数等）
# ============================================================

meta = []
for hw_path in tqdm(hw_files, desc='扫描训练井'):
    wid = hw_path.stem.split('__')[0]
    df = pd.read_csv(hw_path, low_memory=False)
    has_tvt = 'TVT' in df.columns and df['TVT'].notna().any()
    tvt = df['TVT'].dropna() if has_tvt else pd.Series(dtype=float)
    tvti = df['TVT_input'].dropna() if 'TVT_input' in df.columns else pd.Series(dtype=float)
    eval_zone = df['TVT_input'].isna().sum() if 'TVT_input' in df.columns else 0
    meta.append({
        'well_id': wid,
        'n_rows': len(df),
        'n_tvt_known': tvt.notna().sum(),
        'n_tvt_input_known': tvti.notna().sum(),
        'n_eval_zone': eval_zone,
        'tvt_min':  tvt.min()  if len(tvt)  > 0 else np.nan,
        'tvt_max':  tvt.max()  if len(tvt)  > 0 else np.nan,
        'tvt_mean': tvt.mean() if len(tvt)  > 0 else np.nan,
        'tvt_std':  tvt.std()  if len(tvt)  > 0 else np.nan,
        'tvt_range': tvt.max() - tvt.min() if len(tvt) > 0 else np.nan,
        'GR_mean': df['GR'].mean() if 'GR' in df.columns else np.nan,
        'GR_std':  df['GR'].std()  if 'GR' in df.columns else np.nan,
        'MD_min':  df['MD'].min(),
        'MD_max':  df['MD'].max(),
        'Z_min':   df['Z'].min(),
        'Z_max':   df['Z'].max(),
        'has_png': (TRAIN / f'{wid}.png').exists(),
    })

meta_df = pd.DataFrame(meta).set_index('well_id')
meta_df.index.name = 'well_id'
meta_df.sort_index(inplace=True)

print(f'共 {len(meta_df)} 口训练井')
print(f'\n整体 TVT 统计:')
print(f'  范围: {meta_df["tvt_min"].min():.0f} ~ {meta_df["tvt_max"].max():.0f} ft')
print(f'  平均井 TVT 跨度: {meta_df["tvt_range"].mean():.0f} ft')
print(f'\n评估区统计:')
print(f'  有评估区的井: {(meta_df["n_eval_zone"] > 0).sum()}')
print(f'  评估区总行数:  {meta_df["n_eval_zone"].sum():,}')
print(f'  平均每井评估区: {meta_df["n_eval_zone"].mean():.0f} 行')
print(f'\n井深统计:')
print(f'  MD 范围: {meta_df["MD_min"].min():.0f} ~ {meta_df["MD_max"].max():.0f} ft')

# ============================================================
# Cell 4: TVT 分布 & 评估区分布
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# TVT 整体范围
ax = axes[0]
ax.hist(meta_df['tvt_min'].dropna(), bins=60, alpha=0.6, label='min TVT', color='steelblue')
ax.hist(meta_df['tvt_max'].dropna(), bins=60, alpha=0.6, label='max TVT', color='darkorange')
ax.set_xlabel('TVT (ft)')
ax.set_ylabel('井数')
ax.set_title('训练井 TVT 范围分布')
ax.legend()

# 每井 TVT 跨度
ax = axes[1]
ax.hist(meta_df['tvt_range'].dropna(), bins=60, color='seagreen', edgecolor='white')
ax.set_xlabel('TVT 跨度 (ft)')
ax.set_ylabel('井数')
ax.set_title('每井 TVT 跨度 (max - min)')
ax.axvline(meta_df['tvt_range'].median(), color='red', linestyle='--', label=f'中位数={meta_df["tvt_range"].median():.0f}ft')
ax.legend()

# 评估区行数
ax = axes[2]
eval_data = meta_df[meta_df['n_eval_zone'] > 0]['n_eval_zone']
ax.hist(eval_data, bins=60, color='indianred', edgecolor='white')
ax.set_xlabel('评估区行数')
ax.set_ylabel('井数')
ax.set_title(f'评估区行数分布 (n={len(eval_data)} 口井)')
ax.axvline(eval_data.median(), color='red', linestyle='--', label=f'中位数={eval_data.median():.0f}')
ax.legend()

plt.tight_layout()
plt.show()

# ============================================================
# Cell 5: GR 信号分布 & MD 分布
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

ax = axes[0]
ax.hist(meta_df['GR_mean'].dropna(), bins=60, color='purple', edgecolor='white', alpha=0.7)
ax.set_xlabel('平均 GR (API)')
ax.set_ylabel('井数')
ax.set_title('每井平均 Gamma Ray 分布')

ax = axes[1]
ax.hist(meta_df['GR_std'].dropna(), bins=60, color='teal', edgecolor='white', alpha=0.7)
ax.set_xlabel('GR 标准差 (API)')
ax.set_ylabel('井数')
ax.set_title('每井 GR 波动程度')

ax = axes[2]
ax.hist(meta_df['n_rows'], bins=60, color='slategray', edgecolor='white', alpha=0.7)
ax.set_xlabel('行数')
ax.set_ylabel('井数')
ax.set_title(f'每井数据行数 (中位数={meta_df["n_rows"].median():.0f})')
ax.axvline(meta_df['n_rows'].median(), color='red', linestyle='--')

plt.tight_layout()
plt.show()

# ============================================================
# Cell 6: 深挖一口示例井
# ============================================================

sample_well = train_wells[0]
df_hw = pd.read_csv(TRAIN / f'{sample_well}__horizontal_well.csv')
df_tw = pd.read_csv(TRAIN / f'{sample_well}__typewell.csv')

print(f'示例井: {sample_well}')
print(f'\n水平井 ({len(df_hw)} 行, {len(df_hw.columns)} 列):')
print(f'  列名: {list(df_hw.columns)}')
print(f'\n性描述:')
print(df_hw.describe().round(1))
print(f'\n  TVT 已知: {df_hw["TVT"].notna().sum():,} / {len(df_hw):,}')
print(f'  TVT_input 已知: {df_hw["TVT_input"].notna().sum():,} / {len(df_hw):,}')
if 'TVT_input_missing' in df_hw.columns:
    print(f'  TVT_input_missing=1: {(df_hw["TVT_input_missing"]==1).sum():,}')

print(f'\nTypewell ({len(df_tw)} 行, {len(df_tw.columns)} 列):')
print(f'  列名: {list(df_tw.columns)}')
print(f'  Geology 类别: {df_tw["Geology"].unique() if "Geology" in df_tw.columns else "N/A"}')
print(df_tw.head())

# ============================================================
# Cell 7: 单井 TVT 沿 MD 的变化 & GR 沿 TVT 的变化
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(16, 10))

# 水平井: TVT vs MD
ax = axes[0][0]
known = df_hw[df_hw['TVT'].notna()]
eval_zone = df_hw[df_hw['TVT'].isna()] if 'TVT' in df_hw.columns else None
ax.plot(known['MD'], known['TVT'], 'b-', linewidth=1.5, alpha=0.8, label='TVT 已知')
if eval_zone is not None and len(eval_zone) > 0:
    ax.axvspan(eval_zone['MD'].min(), eval_zone['MD'].max(), alpha=0.15, color='red', label='评估区')
ax.set_xlabel('MD (ft)')
ax.set_ylabel('TVT (ft)')
ax.set_title(f'{sample_well} — TVT 沿井轨迹')
ax.legend()
ax.invert_yaxis()

# 水平井: GR vs MD
ax = axes[0][1]
if 'GR' in df_hw.columns:
    ax.plot(df_hw['MD'], df_hw['GR'], 'g-', linewidth=1, alpha=0.7)
    ax.set_xlabel('MD (ft)')
    ax.set_ylabel('GR (API)')
    ax.set_title(f'{sample_well} — GR 沿井轨迹')

# Typewell: GR vs TVT
ax = axes[1][0]
if 'TVT' in df_tw.columns and 'GR' in df_tw.columns:
    ax.plot(df_tw['TVT'], df_tw['GR'], 'brown', linewidth=1, alpha=0.7)
    if 'Geology' in df_tw.columns:
        for geo in df_tw['Geology'].dropna().unique():
            mask = df_tw['Geology'] == geo
            ax.fill_between(df_tw['TVT'].values, df_tw['GR'].min(), df_tw['GR'].max(),
                            where=mask, alpha=0.1, label=geo)
    ax.set_xlabel('TVT (ft)')
    ax.set_ylabel('GR (API)')
    ax.set_title(f'{sample_well} — Typewell GR 曲线')
    ax.invert_xaxis()
    if 'Geology' in df_tw.columns:
        ax.legend(fontsize=8, loc='upper right')

# Typewell: GR 直方图
ax = axes[1][1]
if 'GR' in df_tw.columns:
    ax.hist(df_tw['GR'].dropna(), bins=50, color='brown', alpha=0.7, edgecolor='white')
    ax.set_xlabel('GR (API)')
    ax.set_ylabel('频数')
    ax.set_title(f'{sample_well} — Typewell GR 分布')

plt.tight_layout()
plt.show()

# ============================================================
# Cell 8: 多井 GR 形态对比 (随机采样 6 口井)
# ============================================================

np.random.seed(42)
sample_wells = np.random.choice(train_wells, min(6, len(train_wells)), replace=False)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for i, wid in enumerate(sample_wells):
    ax = axes[i]
    hw = pd.read_csv(TRAIN / f'{wid}__horizontal_well.csv')
    tw = pd.read_csv(TRAIN / f'{wid}__typewell.csv')
    
    # 水平 GR
    ax.plot(hw['MD'], hw['GR'], 'steelblue', linewidth=0.8, alpha=0.8, label='水平 GR')
    # Typewell GR 按比例映射到 MD 轴
    if 'TVT' in tw.columns and 'GR' in tw.columns:
        tvt_norm = (tw['TVT'] - tw['TVT'].min()) / (tw['TVT'].max() - tw['TVT'].min() + 1e-6)
        md_span = hw['MD'].max() - hw['MD'].min()
        tw_x = hw['MD'].min() + tvt_norm * md_span
        ax.plot(tw_x, tw['GR'], 'darkorange', linewidth=0.8, alpha=0.6, label='Typewell GR')
    
    ax.set_title(f'{wid} (n={len(hw)})')
    ax.set_xlabel('MD (ft)')
    ax.set_ylabel('GR (API)')
    ax.legend(fontsize=7)

plt.tight_layout()
plt.show()

# ============================================================
# Cell 9: 评估区边界分析 — TVT_input 何时变 NaN
# ============================================================

print('='*60)
print('评估区边界分析 — 找几个典型井看 TVT_input 从已知→NaN 的过渡')
print('='*60)

pattern_wells = []
for wid in train_wells[:200]:
    hw = pd.read_csv(TRAIN / f'{wid}__horizontal_well.csv', low_memory=False)
    if 'TVT_input' not in hw.columns:
        continue
    is_nan = hw['TVT_input'].isna()
    if is_nan.sum() > 10 and (~is_nan).sum() > 10:
        pattern_wells.append(wid)
    if len(pattern_wells) >= 3:
        break

fig, axes = plt.subplots(1, len(pattern_wells), figsize=(6*len(pattern_wells), 4))
if len(pattern_wells) == 1:
    axes = [axes]

for i, wid in enumerate(pattern_wells):
    ax = axes[i]
    hw = pd.read_csv(TRAIN / f'{wid}__horizontal_well.csv', low_memory=False)
    
    known_mask = hw['TVT_input'].notna()
    eval_mask  = hw['TVT_input'].isna()
    
    ax.plot(hw['MD'][known_mask], hw['GR'][known_mask], 'steelblue', linewidth=0.8, label='已知区 GR')
    ax.plot(hw['MD'][eval_mask],  hw['GR'][eval_mask],  'indianred', linewidth=1.5, label='评估区 GR')
    
    if known_mask.any():
        boundary = hw['MD'][known_mask].iloc[-1]
        ax.axvline(boundary, color='black', linestyle='--', linewidth=1.5, label=f'边界 MD={boundary:.0f}')
    
    ax.set_xlabel('MD (ft)')
    ax.set_ylabel('GR (API)')
    ax.set_title(f'{wid}: 已知区→评估区 边界')
    ax.legend(fontsize=8)

plt.tight_layout()
plt.show()

for wid in pattern_wells:
    hw = pd.read_csv(TRAIN / f'{wid}__horizontal_well.csv', low_memory=False)
    known = hw[hw['TVT_input'].notna()]
    unknown = hw[hw['TVT_input'].isna()]
    print(f'\n  {wid}:')
    print(f'    已知区: {len(known)} 行, TVT 范围 {known["TVT"].min():.0f}~{known["TVT"].max():.0f}')
    print(f'    评估区: {len(unknown)} 行, 起始 MD={unknown["MD"].min():.0f}')
    print(f'    已知区最后 GR={known["GR"].iloc[-1]:.1f}, 评估区首个 GR={unknown["GR"].iloc[0] if len(unknown)>0 else "N/A"}')

# ============================================================
# Cell 10: 多井 TVT 趋势对比 — 每口井 TVT 沿 normalize 后的井轨迹
# ============================================================

np.random.seed(123)
plot_wells = np.random.choice(train_wells, min(15, len(train_wells)), replace=False)

fig, ax = plt.subplots(figsize=(14, 6))

for wid in plot_wells:
    hw = pd.read_csv(TRAIN / f'{wid}__horizontal_well.csv', low_memory=False)
    if 'TVT' not in hw.columns or hw['TVT'].notna().sum() < 10:
        continue
    known = hw[hw['TVT'].notna()]
    progress = np.arange(len(known)) / max(len(known)-1, 1)
    ax.plot(progress, known['TVT'], alpha=0.5, linewidth=0.8)

ax.set_xlabel('井轨迹进度 (0=起点, 1=终点)')
ax.set_ylabel('TVT (ft)')
ax.set_title(f'{len(plot_wells)} 口随机井的 TVT 沿井轨迹变化')
ax.invert_yaxis()
plt.tight_layout()
plt.show()

# ============================================================
# Cell 11: PNG 地质剖面图预览
# ============================================================

import matplotlib.image as mpimg

png_files = sorted(TRAIN.glob('*.png'))[:4]
if png_files:
    fig, axes = plt.subplots(1, len(png_files), figsize=(5*len(png_files), 5))
    if len(png_files) == 1:
        axes = [axes]
    for i, png_path in enumerate(png_files):
        img = mpimg.imread(png_path)
        axes[i].imshow(img)
        axes[i].set_title(png_path.stem, fontsize=10)
        axes[i].axis('off')
    plt.suptitle('训练井 PNG 地质剖面图示例', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.show()
else:
    print('未找到 PNG 文件')

# ============================================================
# Cell 12: 总结
# ============================================================

print('='*60)
print('EDA 总结')
print('='*60)
print(f'''
数据规模:
  训练井:    {len(train_wells)} 口
  测试示例:  {len(test_wells)} 口 (仅格式参考)
  真实测试:  ~200 口 (隐藏的私有集)
  sample_submission: {len(ss):,} 行

每口井:
  水平井 CSV: MD, X, Y, Z, TVT(目标), GR, TVT_input(训练区/评估区边界),
              ANCC, ASTNU, ASTNL, EGFDU, EGFDL, BUDA (地层界面深度)
  Typewell CSV: TVT, GR, Geology (参考井的标准剖面)

TVT 特征:
  整体范围: {meta_df["tvt_min"].min():.0f} ~ {meta_df["tvt_max"].max():.0f} ft
  平均每井 TVT 跨度: {meta_df["tvt_range"].mean():.0f} ft

评估区:
  平均大小: {meta_df["n_eval_zone"].mean():.0f} 行/井

核心思路:
  评估区内的 TVT 未知 → 通过 GR 曲线匹配 + Z 偏移推断当前位于 Typewell 的哪一段
''')

print('分析完成。')
