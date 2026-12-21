"""실제 동결 메타데이터와 모의 학습 기록으로 T4 실험의 입력과 완료 검사를 확인한다."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import zipfile

from experiments.cub_taylor_kd import b0_recovered_kd as kd, rq1_t4 as t4


class T4Test(unittest.TestCase):
    def setUp(self):
        package = Path(__file__).parent / 'runtime/KD_OFFICIAL_FOLLOWUP_v1.zip'
        with zipfile.ZipFile(package) as archive:
            self.pin = json.loads(archive.read('vendor_base/configs/readonly_inputs.json'))['datasets']['cub200']
            cfg = json.loads(archive.read('vendor_base/vendor/native_parent/vendor/cub/configs/experiment.json'))
        self.cfg = dict(cfg, dataset='cub200', num_classes=200)
        self.baseline = self.pin['baseline_execution_runtime']
        self.observed = dict(self.baseline, gpu='Tesla T4')

    def test_separate_t4_contract(self):
        for name in ('Tesla T4', 'NVIDIA T4'):
            pin = t4._t4_pin(self.cfg, self.pin, dict(self.observed, gpu=name))
            self.assertEqual(pin['baseline_execution_runtime']['gpu'], 'NVIDIA L4')
            self.assertNotIn('rq1_t4_runtime', self.pin)
            for teacher in ('B0rec40', 'B0rec60'):
                contract = kd.contract_for(self.cfg, pin, 42, {'name': teacher}, {}, 'kd')
                self.assertEqual(contract['rq1_t4_runtime']['gpu'], name)
                self.assertIn(f'{teacher}_T4/', contract['job'])
            with self.assertRaises(ValueError):
                kd.contract_for(self.cfg, pin, 42, {'name': 'B0rec'}, {}, 'kd')

    def test_reject_other_devices_versions_and_changed_recipe(self):
        for change in (dict(gpu='NVIDIA L4'), dict(gpu='Tesla T40'), dict(amp_enabled=False),
                       dict(device_type='cpu'), dict(torch_cuda='12.1'), dict(python_major_minor=[3, 12]),
                       dict(versions=dict(self.baseline['versions'], torch='other'))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                t4._t4_pin(self.cfg, self.pin, dict(self.observed, **change))
        with self.assertRaises(ValueError):
            t4._t4_pin(dict(self.cfg, batch_size=8), self.pin, self.observed)
        with self.assertRaises(ValueError):
            t4._t4_pin(self.cfg, dict(self.pin, split_id='other'), self.observed)

    def test_only_local_cub_cache_and_original_initializations(self):
        for path in ('/content/drive/MyDrive/cache', '/content/../tmp/cache'):
            with self.assertRaises(ValueError):
                t4.ensure_dataset('cub200', 'input', path)
        for args in (('cub200', 'baseline', 42), ('cub200', 'initial', 45), ('other', 'initial', 42)):
            with self.assertRaises(ValueError):
                t4.native_saved(*args)

    def test_completion_requires_t4_execution_history_and_validation_best(self):
        pin = t4._t4_pin(self.cfg, self.pin, self.observed)
        contract = kd.contract_for(self.cfg, pin, 42, {'name': 'B0rec40'}, {}, 'kd')
        history = [dict(epoch=e, val_accuracy_pct=75., train_loss=.1, val_loss=.2) for e in range(1, 61)]
        history[3]['val_loss'] = history[4]['val_loss'] = .15
        execution = dict(epochs=60, seed=42, config=self.cfg, model_spec=t4.STUDENT_SPEC, max_batches=None,
                         backbone_lr=None, head_lr=None, head_warmup_epochs=0, runtime=self.observed)
        fields = dict(contract=contract, model_spec=t4.STUDENT_SPEC, model_state='model', model_digest='model')
        files = {
            'contract.json': contract, 'history.json': history,
            'status.json': dict(state='complete', device='cuda', completed_epochs=60, planned_epochs=60),
            'best.pt': dict(fields, epoch=3, val_metrics=dict(accuracy_pct=75., loss=.15)),
            'last.pt': dict(fields, epoch=59, history=history, best_accuracy=75., best_loss=.15,
                            execution=execution, rng_state=[1], scaler_state=[1], optimizer_state={'state': [1]}),
        }

        def verify(records):
            def read(path):
                return records[path.name]
            io = SimpleNamespace(json_read=read, checkpoint_read=read, model_state_identity=str)
            return t4._verify_records(io, Path('fixture'), contract, t4.STUDENT_SPEC)

        self.assertEqual(verify(files), files['best.pt'])
        for file, changes in [('best.pt', dict(epoch=4)), ('best.pt', dict(model_digest='other')),
                              ('last.pt', dict(execution=dict(execution, runtime=self.baseline))),
                              ('last.pt', dict(scaler_state={})), ('last.pt', dict(contract={})),
                              ('status.json', dict(completed_epochs=59))]:
            with self.subTest(file=file, changes=changes), self.assertRaises(ValueError):
                verify({**files, file: {**files[file], **changes}})
        invalid = copy.deepcopy(files)
        invalid['history.json'][0]['train_loss'] = float('nan')
        with self.assertRaises(ValueError):
            verify(invalid)


if __name__ == '__main__':
    unittest.main()
