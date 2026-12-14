"""RQ1 Colab 패키지의 파일 범위, 재현성, 노트북과의 연결을 검사한다."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

from tools import prepare_rq1_colab as package


class PrepareColabTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        for name in package.FILES:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
        self.notebook = self.root / package.NOTEBOOK
        self.notebook.parent.mkdir()
        self.template = json.dumps({'cells': [
            {'cell_type': 'code', 'source': [package.PIN + '\n', 'DATA_ROOT = None\n']},
        ]})
        self.notebook.write_text(self.template, encoding='utf-8')

    def test_only_selected_files_and_fixed_hash(self):
        (self.root / 'experiments/best.pth').write_bytes(b'excluded')
        (self.root / '.env').write_bytes(b'excluded')
        source, colab = package.prepare(self.root)
        self.assertEqual(source, self.root / 'outputs/rq1_colab/rq1_source.zip')
        self.assertEqual(colab, self.root / 'outputs/rq1_colab/kd_RQ1_colab.ipynb')
        data = source.read_bytes()
        with zipfile.ZipFile(source) as archive:
            self.assertEqual(archive.namelist(), sorted(package.FILES))
            for name in package.FILES:
                self.assertEqual(archive.read(name), name.encode())
        digest = hashlib.sha256(data).hexdigest()
        self.assertEqual(colab.read_text(), self.template.replace('None', repr(digest), 1))
        self.assertEqual(self.notebook.read_text(), self.template)
        (self.root / package.FILES[0]).touch()
        package.prepare(self.root)
        self.assertEqual(source.read_bytes(), data)

    def test_optional_package_and_updated_source(self):
        source, colab = package.prepare(self.root)
        first = colab.read_bytes()
        init = 'experiments/__init__.py'
        (self.root / init).write_bytes(b'')
        package.prepare(self.root)
        with zipfile.ZipFile(source) as archive:
            self.assertIn(init, archive.namelist())
        self.assertNotEqual(first, colab.read_bytes())

    def test_invalid_pin_or_missing_file(self):
        for replacement in ('', package.PIN + '\\n' + package.PIN):
            self.notebook.write_text(self.template.replace(package.PIN, replacement))
            with self.assertRaisesRegex(ValueError, 'SOURCE_ZIP_SHA256'):
                package.prepare(self.root)
        self.notebook.write_text(self.template)
        (self.root / package.FILES[0]).unlink()
        with self.assertRaises(FileNotFoundError):
            package.prepare(self.root)
        self.assertFalse((self.root / 'outputs').exists())

    def test_reject_link_to_unlisted_source(self):
        path = self.root / package.FILES[0]
        path.unlink()
        path.symlink_to(self.notebook)
        with self.assertRaisesRegex(ValueError, '심볼릭 링크'):
            package.prepare(self.root)

    def test_t4_files_are_isolated(self):
        for name in (*package.FILES, package.T4_MODULE, package.NOTEBOOK):
            (self.root / name).write_bytes((package.ROOT / name).read_bytes())
        original = package.prepare(self.root)
        saved = [p.read_bytes() for p in original]
        source, notebook = package.prepare(self.root, t4=True)
        self.assertEqual([p.read_bytes() for p in original], saved)
        self.assertEqual(source.name, 'rq1_t4_source.zip')
        self.assertEqual(notebook.name, 'kd_RQ1_T4_colab.ipynb')
        doc = json.loads(notebook.read_bytes())
        self.assertEqual(doc['metadata']['colab']['gpuType'], 'T4')
        self.assertIn('T4_EXPERIMENT = True', notebook.read_text())
        self.assertIn('START_TRAINING = False', notebook.read_text())
        self.assertNotIn('ONDEVICE_TEAM_EMAILS', notebook.read_text())
        self.assertIn(hashlib.sha256(source.read_bytes()).hexdigest(), notebook.read_text())
        with zipfile.ZipFile(source) as archive:
            self.assertEqual(archive.namelist(), sorted([*package.FILES, package.T4_MODULE]))
        for cell in doc['cells']:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), cell['id'], 'exec')

    def test_real_notebook_and_offline_bundle(self):
        for name in (*package.FILES, package.NOTEBOOK):
            (self.root / name).write_bytes((package.ROOT / name).read_bytes())
        source, notebook = package.prepare(self.root)
        cells = json.loads(notebook.read_bytes())['cells']
        for cell in cells:
            if cell['cell_type'] == 'code':
                self.assertIsNone(cell['execution_count'])
                self.assertFalse(cell['outputs'])
                compile(''.join(cell['source']), cell['id'], 'exec')
        self.assertIn('START_TRAINING = False', notebook.read_text())
        self.assertIn(hashlib.sha256(source.read_bytes()).hexdigest(), notebook.read_text())
        with zipfile.ZipFile(source) as archive:
            work = self.root / 'standalone'
            archive.extractall(work)
        result = subprocess.run(
            [sys.executable, '-B', 'docs/results/cub_rq1_matched_recovery/compare_rq1.py'],
            cwd=work, capture_output=True, text=True, check=True)
        self.assertIn('15/21', result.stdout)


if __name__ == '__main__':
    unittest.main()
