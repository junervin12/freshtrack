from pathlib import Path

REQUIRED = [
    'README.md',
    'DATA_AVAILABILITY.md',
    'CODE_AVAILABILITY.md',
    'REPRODUCIBILITY.md',
    'notebooks/01_freshtrack_e_nose_modeling_pipeline.ipynb',
    'outputs/figures',
    'outputs/tables',
    'outputs/models',
]

root = Path(__file__).resolve().parents[1]
missing = [p for p in REQUIRED if not (root / p).exists()]
if missing:
    print('Missing required paths:')
    for p in missing:
        print('-', p)
    raise SystemExit(1)
print('Repository structure check passed.')
