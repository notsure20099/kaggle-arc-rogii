# ROGII Wellbore Geology Prediction

[Kaggle Code Competition](https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction) — predict TVT (True Vertical Thickness) from drilling data.

## Quick Start (New Computer)

### 1. Clone & Install

```bash
git clone https://github.com/notsure20099/kaggle-arc-rogii.git
cd kaggle-arc-rogii
pip install kaggle pandas numpy
```

### 2. Prepare Data

Download the competition data zip from Kaggle and extract to `ROGII/data/`:

```
ROGII/data/
   sample_submission.csv
   train/   (*.csv, *.png)
   test/    (*.csv)
```

> The `data/` directory is gitignored. The test set here only has 3 sample wells.  
> When submitted, Kaggle replaces `test/` with the real hidden 200-well test set.

### 3. Set Kaggle API Key

Get your API key from https://www.kaggle.com/settings/api, then:

**Windows (PowerShell):**
```powershell
$env:KAGGLE_API_TOKEN = "your-api-key"
```

**Linux/Mac:**
```bash
export KAGGLE_API_TOKEN="your-api-key"
```

### 4. Submit

```bash
# Method A: Use the helper script
python ROGII/scripts/submit.py

# Method B: Manual CLI
kaggle kernels push -p ROGII/notebooks/anchor_baseline/
# Wait for notebook to complete, then:
kaggle competitions submit \
  -c rogii-wellbore-geology-prediction \
  -f submission.csv \
  -k notsure20099/rogii-anchor-baseline \
  -v 1 \
  -m "Anchor baseline"
```

### 5. Check Score

```bash
kaggle competitions submissions -c rogii-wellbore-geology-prediction
```

## Project Structure

```
ROGII/
  data/                (gitignored - competition data)
  scripts/             Local Python scripts
    eda.py             Exploratory data analysis
    well_stats.py      Per-well statistics
    submit.py          Submission pipeline helper
  notebooks/           Kaggle notebooks
    anchor_baseline/   Moving anchor baseline
  public_codes/        Reference code from the repository
```

## Current Score

| Method | RMSE | Rank Reference |
|--------|------|----------------|
| Random | 880.0 | — |
| Moving Anchor | 15.88 | — |
| 1st Place | ~6.69 | 🥇 |
