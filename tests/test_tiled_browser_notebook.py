"""Exercise the actual notebook cells without contacting Tiled or reading images."""
import ast
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import re
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd
from IPython.display import HTML


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'notebooks' / 'browse_tiled.ipynb'


class MetadataRun:
    def __init__(self, scan_id, cycle='2026-1', proposal=319665, sample='ksr216'):
        self.start = dict(scan_id=scan_id, time=1700000000 + scan_id,
                          cycle=cycle, proposal_id=proposal, institution='NIST',
                          project_name='Randazzo', sample_name=sample,
                          sample_id=sample, plan_name='list_scan',
                          RSoXS_Main_DET='SAXS', uid=f'uid-{scan_id}')
        self.stop = dict(exit_status='success', num_events={'primary': 2})

    def __getattr__(self, name):
        raise AssertionError(f'Search attempted to read non-metadata: {name}')


class MetadataCatalog:
    def __init__(self, runs, queries=None):
        self.runs = runs
        self.queries = queries if queries is not None else []

    def __len__(self):
        return len(self.runs)

    def items(self):
        return [(run.start['uid'], run) for run in self.runs]

    def search(self, query):
        self.queries.append(query)
        if hasattr(query, 'pattern'):
            selected = [run for run in self.runs
                        if re.search(query.pattern, str(run.start.get(query.key, '')))]
        else:
            selected = [run for run in self.runs
                        if run.start.get(query.key) == query.value]
        return MetadataCatalog(selected, self.queries)


class TiledBrowserNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Exercise the real installed searchCatalog method with metadata-only
        # clients. The method itself must never request primary/baseline images.
        from PyHyperScattering.SST1RSoXSDB import SST1RSoXSDB
        cls.loader_class = SST1RSoXSDB

    def setUp(self):
        self.notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
        self.cells = {cell['id']: cell for cell in self.notebook['cells']}
        self.shown = []
        self.loader = self.loader_class.__new__(self.loader_class)
        self.loader.c = MetadataCatalog([
            MetadataRun(110700), MetadataRun(110701, sample='<ksr217>'),
            MetadataRun(42, cycle='2025-1', proposal=316980),
            MetadataRun(110702, proposal=999999),
        ])
        self.namespace = dict(load=self.loader, display=self.shown.append, HTML=HTML)

    def execute(self, identifier='tiled-browser-search', **settings):
        # Search tests use fixed metadata fixtures, independently of whichever
        # proposal/cycle/table height the user last saved in the notebook.
        if identifier == 'tiled-browser-search':
            for name, value in dict(CYCLE='2026-1', PROPOSAL_ID=319665,
                                    PROJECT='Randazzo', PLAN=None, SAMPLE_NAME=None,
                                    SAMPLE_ID=None, SCAN_ID=None, TABLE_HEIGHT_PX=400).items():
                settings.setdefault(name, value)
        tree = ast.parse(''.join(self.cells[identifier]['source']))
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name) and target.id in settings:
                    node.value = ast.Constant(settings[target.id])
        ast.fix_missing_locations(tree)
        self.output = io.StringIO()
        with redirect_stdout(self.output):
            exec(compile(tree, identifier, 'exec'), self.namespace)

    def test_notebook_valid_sources_and_independent(self):
        self.assertEqual(self.notebook['nbformat'], 4)
        self.assertEqual(self.notebook['nbformat_minor'], 5)
        ids = [cell['id'] for cell in self.notebook['cells']]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(re.fullmatch(r'[A-Za-z0-9_-]{1,64}', value) for value in ids))
        self.assertEqual(self.notebook['metadata']['kernelspec']['name'], 'python3')
        self.assertEqual(len(self.notebook['cells']), 5)
        for cell in self.notebook['cells']:
            if cell['cell_type'] == 'code':
                tree = ast.parse(''.join(cell['source']))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                        self.assertNotIn(node.func.attr, ('loadRun', 'read', 'to_csv', 'write_text'))
                self.assertNotIn('rsoxs_unified_workup', ''.join(cell['source']))

    def test_connection_uses_expected_endpoint_and_raw_catalog(self):
        phs = ModuleType('PyHyperScattering')
        phs.load = SimpleNamespace(SST1RSoXSDB=lambda **kwargs: kwargs)
        client = ModuleType('tiled.client')
        requests = []
        def from_uri(uri, **kwargs):
            requests.append((uri, kwargs))
            return {'rsoxs': {'raw': self.loader.c}}
        client.from_uri = from_uri
        tiled = ModuleType('tiled')
        tiled.client = client
        with patch.dict(sys.modules, {'PyHyperScattering': phs, 'tiled': tiled,
                                     'tiled.client': client}):
            self.execute('tiled-browser-connect')
        self.assertEqual(requests[0][0], 'https://tiled.nsls2.bnl.gov')
        self.assertEqual(requests[0][1]['timeout'].read, 60.0)
        self.assertEqual(self.namespace['load']['corr_mode'], 'none')
        self.assertIs(self.namespace['load']['catalog'], self.loader.c)

    def test_default_real_search_metadata_only_and_scroll_table(self):
        self.execute(DISPLAY_LIMIT=1)
        self.assertEqual(self.namespace['df'].scan_id.tolist(), [110701, 110700])
        self.assertEqual(len(self.shown), 1)
        html = self.shown[0].data
        self.assertIn('height: 400px', html)
        self.assertIn('overflow: auto', html)
        self.assertIn('&lt;ksr217&gt;', html)
        self.assertNotIn('<ksr217>', html)
        self.assertIn('displaying 1', self.output.getvalue())
        queries = self.loader.c.queries
        self.assertEqual([query.key for query in queries], ['cycle', 'proposal_id', 'project_name'])
        self.assertEqual(queries[1].value, 319665.0)

    def test_legacy_filters_and_sample_filters(self):
        self.execute(CYCLE='2025-1', PROPOSAL_ID=316980, PLAN='list_scan')
        self.assertEqual(self.namespace['df'].scan_id.tolist(), [42])
        self.execute(SAMPLE_ID='^ksr', SCAN_ID=110700)
        self.assertEqual(self.namespace['df'].scan_id.tolist(), [110700])

    def test_empty_catalog_is_not_a_connection_exception(self):
        with self.assertWarns(UserWarning):
            self.execute(SAMPLE_NAME='absent-sample')
        self.assertTrue(self.namespace['df'].empty)
        self.assertFalse(self.shown)
        self.assertIn('No accessible scans', self.output.getvalue())

    def test_failed_search_clears_old_df_and_propagates_error(self):
        self.namespace['df'] = pd.DataFrame({'scan_id': [999]})
        with patch.object(self.loader, 'searchCatalog', side_effect=TimeoutError('network timeout')):
            with self.assertRaisesRegex(TimeoutError, 'network timeout'):
                self.execute()
        self.assertIsNone(self.namespace['df'])
        self.assertFalse(self.shown)

    def test_none_default_renders_every_match_beyond_the_old_limit(self):
        tree = ast.parse(''.join(self.cells['tiled-browser-search']['source']))
        default = next(node.value for node in tree.body if isinstance(node, ast.Assign)
                       and isinstance(node.targets[0], ast.Name)
                       and node.targets[0].id == 'DISPLAY_LIMIT')
        self.assertIsNone(ast.literal_eval(default))
        self.loader.c = MetadataCatalog([MetadataRun(scan_id) for scan_id in range(1000, 1301)])
        self.execute()
        self.assertEqual(len(self.namespace['df']), 301)
        self.assertIs(self.namespace['displayed_rows'], self.namespace['df'])
        body = self.shown[0].data.split('<tbody>', 1)[1].split('</tbody>', 1)[0]
        self.assertEqual(body.count('<tr>'), 301)
        self.assertIn('displaying 301', self.output.getvalue())
        self.assertIn('1000', body)
        self.assertIn('1300', body)

    def test_integer_limit_still_keeps_all_matches_in_df(self):
        self.execute(DISPLAY_LIMIT=1)
        self.assertEqual(len(self.namespace['df']), 2)
        self.assertEqual(len(self.namespace['displayed_rows']), 1)
        self.assertIn('displaying 1', self.output.getvalue())
        self.execute(DISPLAY_LIMIT=50)
        self.assertEqual(len(self.namespace['displayed_rows']), 2)
        self.assertIn('displaying 2', self.output.getvalue())

    def test_none_is_allowed_for_limit_only(self):
        self.execute(DISPLAY_LIMIT=None)
        self.assertEqual(len(self.namespace['displayed_rows']), 2)
        with self.assertRaisesRegex(ValueError, 'TABLE_HEIGHT_PX'):
            self.execute(TABLE_HEIGHT_PX=None)

    def test_display_settings_validation_and_unfiltered_guard(self):
        for value in (0, -1, True, 1.5):
            for name in ('DISPLAY_LIMIT', 'TABLE_HEIGHT_PX'):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    self.execute(**{name: value})
        with self.assertRaisesRegex(ValueError, 'at least one filter'):
            self.execute(CYCLE=None, PROPOSAL_ID=None, PROJECT=None)


if __name__ == '__main__':
    unittest.main()
