#!/usr/bin/env python3
"""
ROGII Submission Helper
Usage: python scripts/submit.py

Requires:
  - KAGGLE_API_TOKEN environment variable set
  - kaggle CLI installed (pip install kaggle)

This script pushes the anchor baseline notebook to Kaggle and submits it.
"""
import os
import sys
import subprocess
from pathlib import Path

COMPETITION = 'rogii-wellbore-geology-prediction'
NOTEBOOK_SLUG = 'notsure20099/rogii-anchor-baseline'
NOTEBOOK_DIR = Path(__file__).resolve().parent.parent / 'notebooks' / 'anchor_baseline'


def check_env():
    api_token = os.environ.get('KAGGLE_API_TOKEN', '')
    if not api_token:
        print('[ERROR] KAGGLE_API_TOKEN environment variable not set.')
        print('  Get your API key from: https://www.kaggle.com/settings/api')
        print('  Then run: set KAGGLE_API_TOKEN=your-api-key  (Windows)')
        print('        or: export KAGGLE_API_TOKEN=your-api-key  (Linux/Mac)')
        sys.exit(1)
    print(f'[OK] KAGGLE_API_TOKEN found')


def check_kaggle_cli():
    try:
        result = subprocess.run(['kaggle', '--version'], capture_output=True, text=True)
        if result.returncode != 0:
            raise FileNotFoundError()
        print('[OK] kaggle CLI found')
    except FileNotFoundError:
        print('[ERROR] kaggle CLI not installed. Run: pip install kaggle')
        sys.exit(1)


def check_notebook():
    if not NOTEBOOK_DIR.exists():
        print(f'[ERROR] Notebook directory not found: {NOTEBOOK_DIR}')
        sys.exit(1)
    ipynb_files = list(NOTEBOOK_DIR.glob('*.ipynb'))
    if not ipynb_files:
        print(f'[ERROR] No .ipynb file found in {NOTEBOOK_DIR}')
        sys.exit(1)
    print(f'[OK] Notebook: {ipynb_files[0].name}')


def push_notebook():
    print(f'\n=== Pushing notebook to Kaggle ===')
    result = subprocess.run(
        ['kaggle', 'kernels', 'push', '-p', str(NOTEBOOK_DIR)],
        capture_output=True, text=True
    )
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        # Try to extract version from error message
    return result.returncode == 0


def get_latest_version():
    result = subprocess.run(
        ['kaggle', 'kernels', 'list', '--user', NOTEBOOK_SLUG.split('/')[0]],
        capture_output=True, text=True
    )
    # Look for our notebook in the output
    for line in result.stdout.split('\n'):
        if NOTEBOOK_SLUG.split('/')[1] in line:
            parts = line.split()
            if parts:
                return parts[0]
    return None


def submit():
    print(f'\n=== Submitting to competition ===')
    result = subprocess.run(
        ['kaggle', 'kernels', 'status', NOTEBOOK_SLUG],
        capture_output=True, text=True
    )
    print(result.stdout.strip())
    if 'COMPLETE' not in result.stdout:
        print('[WARN] Notebook still running. Wait and try again.')
        return False

    result = subprocess.run([
        'kaggle', 'competitions', 'submit',
        '-c', COMPETITION,
        '-f', 'submission.csv',
        '-k', NOTEBOOK_SLUG,
        '-v', '1',
        '-m', 'Anchor baseline'
    ], capture_output=True, text=True)

    if result.returncode == 0:
        print('[OK] Submission queued!')
        return True
    else:
        print(result.stderr)

        # Try to get the correct version
        status_result = subprocess.run(
            ['kaggle', 'kernels', 'status', NOTEBOOK_SLUG],
            capture_output=True, text=True
        )
        print(status_result.stdout)
        return False


def check_score():
    print(f'\n=== Checking score ===')
    result = subprocess.run(
        ['kaggle', 'competitions', 'submissions', '-c', COMPETITION],
        capture_output=True, text=True
    )
    print(result.stdout)


def main():
    print('=' * 60)
    print('ROGII Submission Pipeline')
    print('=' * 60)

    check_env()
    check_kaggle_cli()
    check_notebook()

    if push_notebook():
        print('\nWaiting 30s for notebook to run...')
        import time; time.sleep(30)

        if submit():
            print('\nWaiting 30s for score...')
            import time; time.sleep(30)
            check_score()
    else:
        print('\nPush failed. Check the error above.')


if __name__ == '__main__':
    main()
