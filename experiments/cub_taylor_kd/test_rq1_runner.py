"""GPU와 Drive를 사용하지 않고 구간별 실행, 중단, 재개와 결과 분리를 검사한다."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from experiments.cub_taylor_kd import b0_recovered_kd as kd
from experiments.cub_taylor_kd import rq1_runner as runner


class RunnerTest(unittest.TestCase):
    def setUp(self):
        output = tempfile.TemporaryDirectory()
        self.addCleanup(output.cleanup)
        self.root = Path(output.name)
        self.teachers = {b: (object(), {'name': f'B0rec{b}', 'sha256': str(b)}) for b in (40, 60)}
        self.load = Mock(return_value=([], []))
        self.calls = []
        self.args = dict(teachers=self.teachers, initials={s: {'seed': s} for s in kd.SEEDS},
                         root=self.root, cfg={}, pin={'split_id': 'cub'}, module=None,
                         sets={}, code_id='kd', source_id='zip', load_test=self.load)
        self.t4 = dict(self.args['pin'], rq1_t4_runtime={'gpu': 'Tesla T4', 'torch_cuda': '13.0'})

    def train(self, *, seed, teacher_ref, drive_root, stop_after_epoch, **kwargs):
        self.calls.append((teacher_ref['name'], seed))
        folder = drive_root / f'seed_{seed}'
        folder.mkdir(exist_ok=True)
        contract = kd.contract_for(kwargs['cfg'], kwargs['pin'], seed, teacher_ref,
                                   self.args['initials'][seed], kwargs['code_id'])
        (folder / 'contract.json').write_text(json.dumps(contract))
        (folder / 'last.pt').touch()
        return {'seed': seed, 'state': 'paused' if stop_after_epoch else 'complete',
                'contract': contract}

    def evaluate(self, results, *, output_dir, **kwargs):
        contract = results[0]['contract']
        name = contract['source']['teacher']['name']
        if 'rq1_t4_runtime' in contract:
            name += '_T4'
        self.assertEqual([r['seed'] for r in results], list(kd.SEEDS))
        (output_dir / 'predictions').mkdir()
        for seed in kd.SEEDS:
            (output_dir / 'predictions' / f'student_{name}_{seed}.csv').write_text('fixture')
        (output_dir / 'student_metrics.csv').write_text(name)
        return []

    def execute(self, *, evaluate=None, **opts):
        with patch.object(kd, 'train_seed', side_effect=self.train, autospec=True), \
             patch.object(kd, 'evaluate_students', side_effect=evaluate or self.evaluate, autospec=True), \
             contextlib.redirect_stdout(io.StringIO()):
            return runner.run(**{**self.args, **opts})

    def test_both_and_resume_after_completion(self):
        self.assertTrue(self.execute())
        self.assertEqual(self.calls, [(f'B0rec{b}', s) for b in (40, 60) for s in kd.SEEDS])
        self.load.assert_called_once()
        for b in (40, 60):
            folder = self.root / f'KD_B0rec{b}'
            job = json.loads((folder / 'seed_42/contract.json').read_bytes())['job']
            self.assertEqual(job, f'cub200/student_KD_GitB0_B0rec{b}/seed_42')
            self.assertEqual((folder / 'results/student_metrics.csv').read_text(), f'B0rec{b}')
        with self.assertRaises(FileExistsError):
            self.execute()
        self.calls.clear()
        self.assertTrue(self.execute(resume=True))
        self.assertFalse(self.calls)
        self.load.assert_called_once()
        (self.root / 'KD_B0rec60/results/student_metrics.csv').write_text('changed')
        with self.assertRaises(ValueError):
            self.execute(resume=True)

    def test_pause_before_test_and_wrong_resume(self):
        self.assertFalse(self.execute(stop_after_epoch=1))
        self.assertEqual(self.calls, [('B0rec40', 42)])
        self.load.assert_not_called()
        self.assertFalse((self.root / 'KD_B0rec60').exists())
        for change in ({'source_id': 'changed'}, {'pin': {'split_id': 'another'}},
                       {'initials': dict.fromkeys(kd.SEEDS, {})}, {'stop_after_epoch': 1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.execute(resume=True, **change)
        self.assertTrue(self.execute(resume=True))

    def test_t4_pause_resume_and_separate_results(self):
        self.assertFalse(self.execute(pin=self.t4, stop_after_epoch=1))
        self.load.assert_not_called()
        plan = json.loads((self.root / 'rq1_run.json').read_bytes())
        self.assertEqual(plan['rq1_t4_runtime'], self.t4['rq1_t4_runtime'])
        self.assertTrue(self.execute(pin=self.t4, resume=True))
        for budget in (40, 60):
            name = f'B0rec{budget}_T4'
            folder = self.root / f'KD_{name}'
            self.assertFalse((self.root / f'KD_B0rec{budget}').exists())
            self.assertEqual((folder / 'results/student_metrics.csv').read_text(), name)
            receipt = json.loads((folder / 'results/complete.json').read_bytes())
            for seed in kd.SEEDS:
                contract = json.loads((folder / f'seed_{seed}/contract.json').read_bytes())
                self.assertEqual(contract['job'], f'cub200/student_KD_GitB0_{name}/seed_{seed}')
                self.assertEqual(contract['rq1_t4_runtime'], plan['rq1_t4_runtime'])
                self.assertEqual(contract['source']['teacher'], self.teachers[budget][1])
                self.assertIn(f'predictions/student_{name}_{seed}.csv', receipt['files'])
        self.calls.clear()
        self.assertTrue(self.execute(pin=self.t4, resume=True))
        self.assertFalse(self.calls)
        self.load.assert_called_once()

    def test_reject_cross_runtime_resume_and_t4_legacy(self):
        with self.assertRaises(ValueError):
            runner.output_dirs(self.root, (80,), t4=True)
        l4 = self.args['pin']
        changed = dict(self.t4, rq1_t4_runtime=dict(self.t4['rq1_t4_runtime'], torch_cuda='12.1'))
        for index, (first, other) in enumerate(((l4, self.t4), (self.t4, l4), (self.t4, changed))):
            with self.subTest(first=first, other=other):
                root = self.root / str(index)
                root.mkdir()
                self.assertFalse(self.execute(root=root, pin=first, stop_after_epoch=1))
                self.calls.clear()
                with self.assertRaises(ValueError):
                    self.execute(root=root, pin=other, resume=True)
                self.assertFalse(self.calls)
        self.load.assert_not_called()

    def test_mixed_gpu_evaluation_rejected_for_same_teacher(self):
        l4 = self.args['pin']
        for pins in ((l4, self.t4, l4), (self.t4, self.t4, l4)):
            results = [self.train(seed=s, teacher_ref=self.teachers[40][1], drive_root=self.root,
                                  stop_after_epoch=None, **dict(self.args, pin=pin))
                       for s, pin in zip(kd.SEEDS, pins)]
            with self.subTest(pins=pins), self.assertRaises(ValueError):
                kd.evaluate_students(results, module=None, test_set=None, test_records=[], hard=[],
                                     output_dir=self.root)

    def test_local_evaluation_is_separate_and_checks_each_seed(self):
        results = [self.train(seed=s, teacher_ref=self.teachers[60][1], drive_root=self.root,
                              stop_after_epoch=None, **dict(self.args, pin=pin))
                   for s, pin in zip(kd.SEEDS, (self.t4, self.args['pin'], self.args['pin']))]
        for row, devices in zip(results[1:], ('T4 1-8, MPS 9-60', 'MPS 1-60')):
            row['contract'].update(local_runtime={'device_type': 'mps'}, train_devices=devices)
        opts = dict(module=None, test_set=None, test_records=[], hard=[], output_dir=self.root)
        with self.assertRaises(ValueError):
            kd.evaluate_students(results, **opts)
        with self.assertRaises(ValueError):
            kd.evaluate_students(results, local_mixed=True, **opts)
        results[1]['contract']['train_devices'] = 'MPS 1-60'
        with self.assertRaises(ValueError):
            kd.evaluate_students(results, local_mixed=True, device='mps', **opts)

    def test_interrupted_second_evaluation_only_retries_second_condition(self):
        def interrupted(results, **kwargs):
            self.evaluate(results, **kwargs)
            if results[0]['contract']['source']['teacher']['name'] == 'B0rec60':
                raise InterruptedError
            return []

        with self.assertRaises(InterruptedError):
            self.execute(evaluate=interrupted)
        self.assertFalse((self.root / 'KD_B0rec60/results').exists())
        self.calls.clear()
        self.assertTrue(self.execute(resume=True))
        self.assertEqual(self.calls, [('B0rec60', s) for s in kd.SEEDS])

    def test_missing_checkpoint_can_only_restart_before_first_epoch(self):
        self.assertFalse(self.execute(stop_after_epoch=1))
        work = self.root / 'KD_B0rec40/seed_42'
        (work / 'last.pt').unlink()
        status = work / 'status.json'
        status.write_text(json.dumps({'completed_epochs': 1, 'state': 'running'}))
        with self.assertRaisesRegex(ValueError, 'last.pt'):
            self.execute(resume=True)
        status.write_text(json.dumps({'completed_epochs': 0, 'state': 'interrupted'}))
        self.assertTrue(self.execute(resume=True))

    def test_teacher_switch_in_saved_contract(self):
        self.assertFalse(self.execute(stop_after_epoch=1))
        work = self.root / 'KD_B0rec40/seed_42'
        path = work / 'contract.json'
        contract = json.loads(path.read_bytes())
        contract['source']['teacher'] = self.teachers[60][1]
        path.write_text(json.dumps(contract))
        with self.assertRaisesRegex(ValueError, 'Teacher'):
            self.execute(resume=True)
        self.assertEqual(len(self.calls), 1)

    def test_legacy_and_invalid_options(self):
        for budgets in ((), (40, 40), (80, 60), (30,), ('40',)):
            with self.subTest(budgets=budgets), self.assertRaises(ValueError):
                runner.output_dirs(self.root, budgets)
        ref = {'name': 'B0rec'}
        self.assertFalse(self.execute(teachers={80: (None, ref)}, load_test=None))
        self.load.assert_not_called()
        self.assertTrue(self.execute(teachers={80: (None, ref)}, resume=True))
        saved = json.loads((self.root / 'seed_42/contract.json').read_bytes())
        self.assertEqual(saved['job'], 'cub200/student_KD_GitB0_B0rec/seed_42')

    def test_mixed_teacher_evaluation_rejected(self):
        results = [self.train(seed=s, teacher_ref=self.teachers[b][1], drive_root=self.root,
                              stop_after_epoch=None, **self.args)
                   for b, s in zip((40, 60, 60), kd.SEEDS)]
        with self.assertRaises(ValueError):
            kd.evaluate_students(results, module=None, test_set=None, test_records=[], hard=[],
                                 output_dir=self.root)
