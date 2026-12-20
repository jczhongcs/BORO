from pathlib import Path
import csv
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parents[4]

def path(relative):
    value = Path(relative)
    if value.is_absolute() or '..' in value.parts:
        raise ValueError('Use a project-relative path')
    target = (ROOT / value).resolve()
    if not target.is_relative_to(ROOT):
        raise ValueError('Path leaves the project')
    return target

def load_study():
    return json.loads(path('experiments/controlled/parameter_study.json').read_text(encoding='utf-8'))

def result_rows():
    study = load_study()
    source = path(study['results']['path'])
    if hashlib.sha256(source.read_bytes()).hexdigest() != study['results']['sha256']:
        raise ValueError('Supplied result table changed')
    with source.open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    expected_count = study['results']['unique_runs']
    if len(rows) != expected_count or len({r['run_id'] for r in rows}) != expected_count:
        raise ValueError(f'Expected {expected_count} unique original runs')
    for r in rows:
        r['seed'] = int(r['seed'])
        r['epochs'] = int(r['epochs'])
        r['test_r95'] = float(r['test_r95'])
        if not math.isfinite(r['test_r95']) or not 0 <= r['test_r95'] <= 1:
            raise ValueError('Invalid test Recall@P95')
    expected = {(c['config_id'], s) for c in study['configurations'] for s in study['seeds']}
    if {(r['config_id'], r['seed']) for r in rows} != expected:
        raise ValueError('Result rows differ from the selected configurations/seeds')
    return rows
