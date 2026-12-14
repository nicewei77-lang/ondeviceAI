"""RQ3의 Test 예측, 집계표, 학습 시점과 실행기 무결성을 CPU에서 검증한다."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / 'docs/results/cub_q3_tiny_vs_b70'
TEST = RESULTS / 'test'
RUN = RESULTS / 'execution'
PAIRS = ('historical', 'pair_1', 'pair_2')
SEEDS = (42, 43, 44)
ROLES = ('teacher', 'seed_42', 'seed_43', 'seed_44')
MODELS = ('tiny', 'b70')
JOBS = [f'{m}_{r}' for m in MODELS for r in ROLES]
TOTAL, HARD = 5794, 1164


def require(condition, context):
    if not condition:
        raise ValueError(context)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def table(path, records, build):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(records[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(records)
    if build:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(buf.getvalue().encode())
    else:
        actual = rows(path)
        require(len(actual) == len(records), path)
        for row, expected in zip(actual, records, strict=True):
            require(row.keys() == expected.keys(), path)
            for key, value in expected.items():
                if isinstance(value, float):
                    require(math.isclose(float(row[key]), value, abs_tol=1e-10, rel_tol=0), (path, key))
                else:
                    require(row[key] == str(value), (path, key))


def validate_inputs():
    cfg = read(RUN / 'config.json')
    info = read(RUN / 'notebooks.json')
    runner = (HERE / 'runner.py').read_bytes()
    book = read(ROOT / 'notebooks/cub_q3_tiny_vs_b70_colab.ipynb')
    blocks = []
    for cell in book['cells']:
        text = ''.join(cell['source'])
        if cell['cell_type'] == 'code':
            require(not cell['outputs'] and cell['execution_count'] is None, 'stored outputs')
            body = text.partition('\n')[2] if text.startswith('%%writefile') else text
            compile(body, cell['id'], 'exec')
            if text.startswith('%%writefile /content/rq3_5729685f_parts/'):
                blocks.append(body.rstrip('\r\n').encode())
    require(len(blocks) == 8, 'runner blocks')
    joined = b'\n\n\n'.join(blocks[:4]) + b'\n\n' + b'\n\n\n'.join(blocks[4:]) + b'\n'
    require(joined == runner, 'notebook runner')
    require(all(n['runner_sha256'] == sha(runner) for n in info['notebooks']), 'runner SHA')
    for kind in ('teacher_zip', 'kd_zip'):
        package = cfg[kind]
        path = ROOT / 'experiments/cub_taylor_kd/runtime' / package['file']
        require(sha(path.read_bytes()) == package['sha256'], path.name)
        with zipfile.ZipFile(path) as z:
            manifest = json.loads(z.read('SOURCE_MANIFEST.json'))
            require(manifest['code_id'] == package['code_id'], 'code ID')
            for key, val in manifest['sha256'].items():
                require(sha(z.read(key)) == val, key)
            split = json.loads(z.read('vendor_base/reference_data/cub200/splits.json'))
            canonical = json.dumps(split, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
            require(sha(canonical) == cfg['split_id'], 'split identity')
    fixed = read(ROOT / 'docs/results/cub_taylor_ce_kl_from_b0/hard_classes.json')['class_ids']
    require(cfg['hard40'] == fixed and len(set(fixed)) == 40, 'B0 Hard40')
    for i, pair in enumerate(PAIRS[1:], 1):
        p = cfg['new_pairs'][pair]['protocol']
        require(p['repo'] == info['frozen_git'] and p['runner_sha256'] == sha(runner), pair)
        require(p['split_id'] == cfg['split_id'] and p['hard40'] == fixed, pair)
        require(p['teacher_seeds'] == [20261013 + i, i] and p['student_seeds'] == list(SEEDS), pair)
    truth = [(r['image_id'], r['label'], int(r['label'] in fixed)) for r in split['test']]
    require(len(truth) == len({r[0] for r in truth}) == TOTAL and sum(r[2] for r in truth) == HARD,
            'Test support')
    return truth


def validate_logs():
    history = rows(RUN / 'history.csv')
    choices = rows(RUN / 'validation.csv')
    plans = {'tiny': (0, 45), 'dense': (0, 20), 'b30': (0, 40), 'b50': (40, 20), 'b70': (60, 20)}
    plans.update({j: (0, 60) for j in JOBS if '_seed_' in j})
    require(len(history) == 1515 and len(choices) == 33, 'history coverage')
    for pair in PAIRS:
        for job, (offset, budget) in plans.items():
            log = [r for r in history if r['pair'] == pair and r['job'] == job]
            choice, = [r for r in choices if r['pair'] == pair and r['job'] == job]
            require([int(r['epoch']) for r in log] == list(range(offset + 1, offset + budget + 1)), job)
            eligible = log[budget * 3 // 4:] if job in ('b30', 'b50', 'b70') else log
            require(eligible == [r for r in log if int(r['eligible'])], job)
            best = min(eligible, key=lambda r: (-float(r['val_accuracy_pct']), float(r['val_loss']), int(r['epoch'])))
            require([r for r in log if int(r['selected'])] == [best], (pair, job))
            for key, r in [('selected', best), ('last', log[-1])]:
                for suffix, field in [('epoch', 'epoch'), ('val_pct', 'val_accuracy_pct'),
                                      ('val_ce', 'val_loss'), ('val_hard_pct', 'val_hard_pct')]:
                    require(choice[f'{key}_{suffix}'] == r[field], (pair, job, field))
                if r['applied_steps']:
                    steps = sum(int(x['applied_steps']) for x in log[:int(r['local_epoch'])])
                    require(steps == int(choice[f'{key}_segment_updates']), job)


def raw_predictions(source, truth, folder):
    """Drive 원본 CSV의 바이트, 이미지 순서와 정답 여부를 점검한다."""
    content = (folder / source['file']).read_bytes()
    require(sha(content) == source['sha256'], source['file'])
    records = list(csv.DictReader(io.StringIO(content.decode('utf-8-sig'))))
    old_tiny = source['pair'] == 'historical' and source['job'].startswith('tiny_')
    if old_tiny:
        old = read(ROOT / 'docs/results/cub_taylor_ce_kl_from_b0/evidence/kd_complete.json')
        legacy = set(old['hard_set']['legacy_auxiliary_class_ids'])
    predictions = []
    for row, (iid, label, flag) in zip(records, truth, strict=True):
        require((int(row['image_id']), int(row['label'])) == (iid, label), (source['file'], iid))
        pred = int(row['prediction'])
        require(int(row['correct']) == int(label == pred) and 0 <= pred < 200, iid)
        require(int(row['is_hard']) == (int(label in legacy) if old_tiny else flag), iid)
        predictions.append(pred)
    return predictions


def test_metrics(truth, folder=None, build=False):
    sources = rows(TEST / 'sources.csv')
    files = {r['key']: r for r in rows(RUN / 'drive_files.csv')}
    require(len(sources) == 24 and len(files) == 233, 'sources')
    for item in files.values():
        require(item['drive_url'].startswith('https://drive.google.com/file/d/')
                and int(item['bytes']) > 0 and len(bytes.fromhex(item['sha256'])) == 32, item['key'])
    full = []
    counts = {}
    for pair in PAIRS:
        path = TEST / pair / 'predictions.csv'
        saved = {}
        if pair != 'historical':
            receipt = read(path.parent / 'RQ_COMPLETE.json')
            require(receipt['state'] == 'complete', pair)
            metrics = path.parent / 'metrics.json'
            require(sha(metrics.read_bytes()) == receipt['files']['metrics.json'], pair)
            saved = {x['teacher'] + '_' + x['job']: x for x in read(metrics)}
            require(set(saved) == set(JOBS), pair)
        wide = [dict(image_id=i, label=y, hard40=h) for i, y, h in truth]
        loaded = [] if build else rows(path)
        if not build:
            for row, item in zip(loaded, wide, strict=True):
                require(all(int(row[k]) == v for k, v in item.items()), 'Test order or mask')
        for job in JOBS:
            src, = [r for r in sources if r['pair'] == pair and r['job'] == job]
            require(files[src['file']]['sha256'] == src['sha256'], job)
            model, role = job.split('_', 1)
            teacher_job = role == 'teacher'
            if pair != 'historical':
                prefix = 'run/' + pair + '/'
                weight = (model + ('/best.pt' if model == 'tiny' else '/best.pth') if teacher_job
                          else 'students/' + model + '/' + role + '/best.pt')
            elif model == 'tiny':
                prefix = 'historical/'
                weight = ('tiny' if teacher_job else role) + '/best.pt'
            else:
                prefix = 'historical/b70/'
                weight = 'B70/selected' if teacher_job else role + '/selected_checkpoint'
                evidence = ROOT / 'docs/results/cub_taylor_ce_kl_from_b0/evidence'
                if teacher_job:
                    original = read(evidence / 'teacher_test__COMPLETE.json')['targets']['70']
                else:
                    records = read(evidence / 'kd_complete.json')['Test_result']['records']
                    original = records['70_' + role[-2:]]
                require(original['metrics']['checkpoint']['sha256'] == src['selected_model_sha256'], job)
                csv_ref, = [f for f in original['artifact_refs'] if f['file'].endswith('.csv')]
                require(csv_ref['sha256'] == src['sha256'], job)
            require(files[prefix + weight]['sha256'] == src['selected_model_sha256'], (pair, job, 'model'))
            if folder:
                pred = raw_predictions(src, truth, folder)
            else:
                pred = [int(r[job]) for r in loaded]
            require(all(0 <= p < 200 for p in pred), job)
            for row, p in zip(wide, pred, strict=True):
                row[job] = p
            hits = sum(y == p for (_, y, _), p in zip(truth, pred))
            hard_hits = sum(h and y == p for (_, y, h), p in zip(truth, pred))
            if saved:
                actual = saved[job]
                require(receipt['files'][job + '.csv'] == src['sha256'], job)
                require((actual['overall_hits'], actual['hard_hits']) == (hits, hard_hits), job)
                require([int(src[k]) for k in ('saved_overall_hits', 'saved_hard_hits')] == [hits, hard_hits], job)
                require(actual['selected_checkpoint_sha256'] == src['selected_model_sha256'], job)
                require(actual['overall_pct'] == 100 * hits / TOTAL and actual['hard_pct'] == 100 * hard_hits / HARD, job)
            counts[pair, model, role] = (hits, hard_hits)
            full.append(dict(pair=pair, teacher=model, evaluated=role, overall_hits=hits,
                             overall_total=TOTAL, overall_pct=100 * hits / TOTAL, hard40_hits=hard_hits,
                             hard40_total=HARD, hard40_pct=100 * hard_hits / HARD))
        table(path, wide, build)
    table(TEST / 'accuracy.csv', full, build)
    return counts


def compare(counts, build):
    summary, deltas, averages = [], [], []
    for pair in PAIRS:
        for model in MODELS:
            row = dict(pair=pair, teacher=model, student_seeds=len(SEEDS))
            for i, (metric, n) in enumerate([('overall', TOTAL), ('hard40', HARD)]):
                hits = [counts[pair, model, r][i] for r in ROLES]
                row[metric + '_teacher_pct'] = 100 * hits[0] / n
                row[metric + '_student_mean_pct'] = 100 * sum(hits[1:]) / (n * len(SEEDS))
                row[metric + '_student_sd_pct'] = statistics.stdev(hits[1:]) * 100 / n
            summary.append(row)
        for role in ROLES:
            diff = [a - b for a, b in zip(counts[pair, 'tiny', role], counts[pair, 'b70', role])]
            deltas.append(dict(pair=pair, evaluated=role, overall_pp=100 * diff[0] / TOTAL, hard40_pp=100 * diff[1] / HARD))
        student = deltas[-3:]
        averages.append(dict(pair=pair, **{k: statistics.mean(r[k] for r in student) for k in ('overall_pp', 'hard40_pp')}))
    new_mean = {k: statistics.mean(r[k] for r in averages[1:]) for k in ('overall_pp', 'hard40_pp')}
    table(TEST / 'summary.csv', summary, build)
    table(TEST / 'paired_differences.csv', deltas, build)
    table(TEST / 'student_differences.csv', averages + [dict(pair='new_pairs_mean', **new_mean)], build)
    for row in averages + [dict(pair='new_pairs_mean', **new_mean)]:
        print(f"{row['pair']:14} Tiny - B70   Overall {row['overall_pp']:+.4f} pp   Hard40 {row['hard40_pp']:+.4f} pp")
    for metric in ('overall', 'hard40'):
        differences = [r[metric + '_pp'] for r in averages]
        new_scores = {
            model: statistics.mean(r[metric + '_student_mean_pct'] for r in summary
                                   if r['pair'] != 'historical' and r['teacher'] == model)
            for model in MODELS
        }
        print(f"{metric}: Tiny higher in {sum(d > 0 for d in differences)}/{len(differences)} pairs, "
              f"range {min(differences):+.2f} to {max(differences):+.2f} pp, "
              f"new pair means Tiny {new_scores['tiny']:.2f}% and B70 {new_scores['b70']:.2f}%")


def compare_sizes():
    sizes = {model: set() for model in MODELS}
    for pair in PAIRS[1:]:
        for row in read(TEST / pair / 'metrics.json'):
            sizes[row['teacher']].add(row['teacher_params'])
    require(all(len(v) == 1 for v in sizes.values()), 'Teacher parameter counts differ between runs')
    tiny, b70 = (next(iter(sizes[model])) for model in MODELS)
    print(f"Teacher parameters: Tiny {tiny:,}, B70 {b70:,}, B70 relative to Tiny {100 * (b70 / tiny - 1):+.2f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, help='Drive CSV root with paths from test/sources.csv')
    parser.add_argument('--build', action='store_true', help='Write derived Test tables from the original CSV files')
    args = parser.parse_args()
    require(not args.build or args.raw, '--build requires --raw')
    truth = validate_inputs()
    validate_logs()
    counts = test_metrics(truth, args.raw, args.build)
    compare(counts, args.build)
    compare_sizes()
    print('Verified 24 Test series, 33 selections and 1,515 training epochs.')
    print('Checked original CSV bytes.' if args.raw else 'Used the published Test predictions.')


if __name__ == '__main__':
    main()
