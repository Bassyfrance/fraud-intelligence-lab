"""Portable configuration; input data are read-only, generated artifacts stay private."""
from pathlib import Path
import argparse
import hashlib
import json
import platform

FILENAME = 'PS_20174392719_1491204439457_log.csv'
EXPECTED_HASH = '16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b'
SPLITS = {'train': (1, 288), 'validation': (289, 336), 'test': (337, 408), 'stress_test': (409, 743)}
COUNTS = {'train': (1729766, 3279), 'validation': (361181, 488), 'test': (524875, 822), 'stress_test': (154587, 3624)}
RECORD_HASHES = {
    'train': '400b36f85e89e3d897edcd5eb6fd1b47373cd18f42f4ddd974b4fa0b15bcf5a1',
    'validation': '5fd2f2b7b2ee1a29c03bb441c7add0ccb24cf8e49f681bd71af6d1ee8ea6fd2a',
    'test': '8b83434aa303886fc3874340acaa60465da3d3bc6788e0ce876f8cc5c1f47ab1',
    'stress_test': '1c9533f53c6d404577d054ac01888332e3dcb9648038cfee3aa5abd882bd46ed',
}
FEATURE_POLICY = {'candidate_predictors': ['type', 'amount'], 'excluded': ['oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest', 'nameOrig', 'nameDest', 'isFlaggedFraud', 'any time-derived feature (hour, day, step)'], 'time_rule': 'step used only for ordering and chronological splitting', 'target': 'isFraud'}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def environment():
    import pandas, numpy, matplotlib
    return {'python': platform.python_version(), 'pandas': pandas.__version__, 'numpy': numpy.__version__, 'matplotlib': matplotlib.__version__}


def cli(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--data-dir', type=Path, required=True, help='Directory containing the original PaySim CSV')
    parser.add_argument('--output-dir', type=Path, required=True, help='Private output directory outside repository and raw-data directory')
    args = parser.parse_args()
    data = args.data_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    repo = Path(__file__).resolve().parents[1]
    require(not output.is_relative_to(repo), 'Output must be outside the repository.')
    require(not output.is_relative_to(data) and not data.is_relative_to(output), 'Use separate data and output directories.')
    raw = data / FILENAME
    require(raw.is_file(), f'Missing CSV: {FILENAME}')
    require(sha256(raw) == EXPECTED_HASH, 'Source SHA-256 does not match reviewed PaySim.')
    run = output / 'paysim_reproduction_v1' / EXPECTED_HASH
    return raw, run
