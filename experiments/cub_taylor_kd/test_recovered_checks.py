"""저장된 기준과 모의 체크포인트로 회복 실험의 구간 선택과 검증 조건을 확인한다."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

from experiments.cub_taylor_kd import recovered_checks as checks
from tools.download_cub_checkpoints import download


class RecoveredTeacherTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        path = Path(__file__).resolve().parents[2] / 'docs/results/cub_b0_recovered/teacher/receipts.json'
        self.records = json.loads(path.read_bytes())['segments']
        hard = checks.fixed_hard()
        self.b0 = dict(file_id=checks.B0_ID, sha256=checks.B0_SHA, model_digest=checks.B0_DIGEST,
                       evaluation_batch_size=8, training_batch_size=16, effective_training_batch=64,
                       validation_ID_identity=checks.VAL_IDS, hard_identity=checks.identity(hard),
                       class_names=[str(i) for i in range(200)])
        self.report = dict(state='complete', new_Teacher_epochs=80, channel_removal_percent=0,
                           B0=self.b0, hard_set=hard, hard_set_id=checks.identity(hard), targets={})
        previous = {'sha256': checks.B0_SHA}
        for end, key, folder in [(40, '30', 'epochs_01_40'), (60, '50', 'epochs_41_60'),
                                 (80, '70', 'epochs_61_80')]:
            record = self.records[f'B0rec{end}']
            source = {'reference': previous}
            recipe = dict(record['recipe'], source_id=checks.identity(source))
            contract = checks.identity(recipe)
            length = recipe['budget']
            index = record['selected_epoch'] - recipe['stream_offset'] - 1
            best = dict(epoch=index, accuracy_pct=85., loss=.6, sha256=record['selected']['sha256'],
                        model_digest=record['model_digest'])
            active = dict(best=best, contract_id=contract, next_epoch=length, fixture=False)
            receipt = dict(state='complete', contract_id=contract, operational_contract_id=record['operational_id'],
                           latest_completed_epoch=length, remote_durable_epoch=length,
                           remote_commit={'active': active}, selected_teacher=record['selected'])
            selected = dict(epoch=index, input_stream_epoch=record['selected_epoch'] - 1,
                            val_accuracy_pct=85., val_loss=.6, parameters=87771464,
                            eligible=True, finite_validation_logits=True)
            export = dict(file='best.pth', sha256=record['best']['sha256'], bytes=1, fixture=False)
            self.report['targets'][key] = dict(
                state='complete', folder=folder, channel_removal_percent=0, new_Teacher_epochs=length,
                recipe=recipe, source=source, experiment_id=contract, operational_id=record['operational_id'],
                checkpoint_receipt=receipt, selected_validation=selected, last_model=record['last'],
                last_validation={'input_stream_epoch': end - 1}, GitHub_export_refs=[export])
            previous = record['last']
            (self.root / folder).mkdir()
            (self.root / folder / 'best.pth').write_bytes(b'x')
        (self.root / 'COMPLETE.json').write_text(json.dumps(self.report))

    def load(self, key, epoch, *, changes=None, **options):
        segment = self.report['targets'][key]
        best = segment['checkpoint_receipt']['remote_commit']['active']['best']
        names = self.b0['class_names']
        value = dict(contract_id=segment['experiment_id'], model_digest=best['model_digest'],
                     pruning_spec=dict(schema='original_index_layout.v1', blocks=[{}] * 36,
                                       method='none_channel_removal_disabled'),
                     validation_accuracy=.85, validation_loss=.6, epoch=epoch, num_classes=200,
                     config=dict(source_B0=self.b0, pruning_recovery_recipe=segment['recipe']),
                     class_names=dict(enumerate(names)), class_names_ordered=names)
        value.update(changes or {})
        model = Mock()
        model.parameters.return_value = [Mock(numel=Mock(return_value=87771464))]
        with patch('experiments.cub_taylor_kd.b0_recovered_kd.load_teacher',
                   return_value=(model, value)) as restore:
            loaded, ref = checks.load_recovered(self.root, None, None, **options)
        self.assertIs(loaded, model)
        restore.assert_called_once_with(self.root / segment['folder'] / 'best.pth',
                                        segment['GitHub_export_refs'][0]['sha256'], None, None)
        return ref

    def test_published_segments_and_default(self):
        for end, key, epoch, name in [(40, '30', 35, 'B0rec40'), (60, '50', 59, 'B0rec60'),
                                      (80, '70', 77, 'B0rec')]:
            with self.subTest(budget=end):
                ref = self.load(key, epoch, budget=end)
                self.assertEqual(ref['name'], name)
                self.assertEqual(ref['sha256'], self.records[f'B0rec{end}']['best']['sha256'])
                folder = self.report['targets'][key]['folder']
                self.assertEqual(ref['file'], f'{self.root.name}/{folder}/best.pth')
        self.assertEqual(self.load('70', 77), self.load('70', 77, budget=80))

    def test_invalid_budgets(self):
        for budget in (None, '40', 40.0, True, 0, 30, 50, 70, 100):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                checks.teacher_selection(self.report, budget=budget)

    def test_published_hash_is_specific_to_budget(self):
        for budget, key, other in [(40, '30', 60), (60, '50', 80), (80, '70', 40)]:
            export = self.report['targets'][key]['GitHub_export_refs'][0]
            with self.subTest(budget=budget), patch.dict(export, sha256=self.records[f'B0rec{other}']['best']['sha256']):
                with self.assertRaises(ValueError):
                    checks.teacher_selection(self.report, budget=budget)
                self.assertEqual(checks.teacher_selection(self.report, budget=budget, published=False)[0], export)

    def test_early_selection_requires_complete_chain(self):
        targets = self.report['targets']
        for part, changes in [(self.report, dict(new_Teacher_epochs=40)),
                              (targets['70'], dict(state='paused')),
                              (targets['50'], dict(last_model={'sha256': 'bad'})),
                              (targets['30'], dict(folder='epochs_41_60'))]:
            with self.subTest(changes=changes), patch.dict(part, changes), self.assertRaises(ValueError):
                checks.teacher_selection(self.report, budget=40)

    def test_reject_wrong_checkpoint(self):
        for changes in [dict(epoch=19), dict(epoch=60), dict(contract_id='wrong'), dict(model_digest='wrong')]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.load('50', 59, budget=60, changes=changes)
        with self.assertRaises(ValueError):
            self.load('70', 77, budget=40)
        (self.root / 'epochs_01_40' / 'best.pth').write_bytes(b'')
        with self.assertRaisesRegex(ValueError, '크기'):
            self.load('30', 35, budget=40)


class RecoveryChecks(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.audit_path = self.root / 'audit.json'
        with zipfile.ZipFile(next((Path(__file__).parent / 'runtime').glob('GIT_B0_*.zip'))) as z:
            rows = json.loads(z.read('vendor_base/reference_data/cub200/splits.json'))['val']
        self.inputs = dict(correct=1001, loss=checks.KNOWN_CE, split_id=checks.SPLIT_ID,
                           source=dict(file_id=checks.B0_ID, sha256=checks.B0_SHA,
                                       bytes=351205675, model_digest=checks.B0_DIGEST),
                           pairs=[(r['image_id'], r['label']) for r in rows],
                           hard=checks.fixed_hard(), batch=8, fp32_eval=True,
                           allow_known_1001=True, audit_path=self.audit_path)

    def decide(self, **changes):
        with contextlib.redirect_stdout(io.StringIO()):
            return checks.validation_decision(**{**self.inputs, **changes})

    def test_explicit_exception(self):
        with self.assertRaises(ValueError):
            self.decide(allow_known_1001=False)
        self.assertFalse(json.loads(self.audit_path.read_bytes())['accepted'])
        self.assertTrue(self.decide()['exception_used'])
        self.assertFalse(self.decide(correct=1000, allow_known_1001=False)['exception_used'])

    def test_other_drift_rejected(self):
        hard = self.inputs['hard']
        pairs = self.inputs['pairs'].copy()
        pairs[0] = (pairs[0][0], pairs[0][1] + 1)
        for changes in [dict(correct=999), dict(correct=1002), dict(loss=checks.KNOWN_CE + 2e-7),
                        dict(correct=1000, loss=.734), dict(batch=16), dict(fp32_eval=False),
                        dict(pairs=pairs), dict(split_id='bad'), dict(loss=float('nan')),
                        dict(source={**self.inputs['source'], 'sha256': '0' * 64}),
                        dict(hard={**hard, 'class_ids': hard['class_ids'][::-1]}),
                        dict(hard={**hard, 'selection_order': hard['selection_order'][::-1]})]:
            with self.subTest(keys=list(changes)), self.assertRaises(ValueError):
                self.decide(**changes)

    def test_prevent_reusing_output(self):
        path = self.root / 'epochs_01_40'
        path.mkdir()
        (path / 'OWNER.json').touch()
        with self.assertRaises(FileExistsError):
            checks.check_output(self.root, kind='teacher', resume=False)
        checks.check_output(self.root, kind='teacher', resume=True)
        (self.root / 'COMPLETE.json').touch()
        with self.assertRaises(ValueError):
            checks.check_output(self.root, kind='teacher', resume=True)

    def test_kd_resume_requires_checkpoint_and_no_published_results(self):
        with self.assertRaises(ValueError):
            checks.check_output(self.root, kind='kd', resume=True)
        work = self.root / 'seed_42'
        work.mkdir()
        (work / 'last.pt').touch()
        checks.check_output(self.root, kind='kd', resume=True)
        (self.root / 'results').mkdir()
        (self.root / 'results/student_metrics.csv').touch()
        with self.assertRaises(ValueError):
            checks.check_output(self.root, kind='kd', resume=True)

    def transfer(self, *, after=None, fields=None, data=b'abc', allow=True):
        record = dict(key='test', file_id='expected', destination='check/best.pth',
                      bytes=3, sha256=hashlib.sha256(b'abc').hexdigest(),
                      provider_version_at_completion='1')
        before = dict(id='expected', size='3', version='3', trashed=False,
                      sha256Checksum=record['sha256'])
        before.update(fields or {})
        service = Mock()
        service.files().get().execute.side_effect = [before, {**before, **(after or {})}]
        class Transfer:
            def __init__(self, stream, *args, **kwargs):
                self.stream = stream

            def next_chunk(self):
                self.stream.write(data)
                return None, True
        http = SimpleNamespace(MediaIoBaseDownload=Transfer)
        with patch.dict(sys.modules, {'googleapiclient.http': http}), contextlib.redirect_stdout(io.StringIO()):
            download(service, record, self.root, allow_version_change=allow)

    def test_version_only(self):
        self.transfer()
        self.assertEqual((self.root / 'check/best.pth').read_bytes(), b'abc')
        self.transfer()
        with self.assertRaises(ValueError):
            self.transfer(fields={'id': 'other'})
        with self.assertRaises(FileExistsError):
            self.transfer(after={'version': '4'})
        (self.root / 'check/best.pth').write_bytes(b'bad')
        with self.assertRaises(FileExistsError):
            self.transfer()

    def test_reject_transfer_mismatch(self):
        for changes in [dict(allow=False), dict(after={'version': '4'}), dict(data=b'abd'),
                        dict(fields={'sha256Checksum': None}), dict(fields={'size': '4'}),
                        dict(fields={'id': 'other'}), dict(fields={'trashed': True}),
                        dict(fields={'sha256Checksum': '0' * 64})]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.transfer(**changes)
            self.assertFalse((self.root / 'check/best.pth').exists())
