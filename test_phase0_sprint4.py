import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from scientific_integrity import comparable_unit, signed_percent, common_start_pairs
from runtime_build import FILES, source_fingerprint


class Sprint4PureTests(unittest.TestCase):
    def test_comparable_labels(self):
        for unit in ('GW', 'Mt CO2/yr', 'billion US$2010/yr', 'million', 'EJ/yr'):
            self.assertTrue(comparable_unit(unit), unit)

    def test_ambiguous_currency(self):
        self.assertFalse(comparable_unit('billion US$2010/yr OR local currency'))
        self.assertFalse(comparable_unit('local currency'))

    def test_unknown_units(self):
        for unit in ('', None, 'N/A', 'multiple', 'unknown', 'unspecified'):
            self.assertFalse(comparable_unit(unit), unit)

    def test_small_positive_change(self):
        self.assertEqual(signed_percent((193.11-192.81)/192.81*100), '+0.156%')

    def test_small_negative_change(self):
        self.assertEqual(signed_percent(-0.2), '-0.2%')

    def test_ordinary_change(self):
        self.assertEqual(signed_percent(-50), '-50%')
        self.assertEqual(signed_percent(46.3), '+46%')

    def test_zero_and_nonfinite(self):
        self.assertEqual(signed_percent(0), '+0%')
        self.assertEqual(signed_percent(float('inf')), 'undefined')
        self.assertEqual(signed_percent(float('nan')), 'undefined')

    def test_common_start_cohort(self):
        pairs = [(10,20,'2030','S','A'), (50,100,'2040','S','B'), (30,60,'2030','S','C')]
        kept, note = common_start_pairs(pairs)
        self.assertEqual(kept, [pairs[0], pairs[2]])
        self.assertIn('1 series with a different starting year excluded', note)
        self.assertEqual(len(pairs), 3)

    def test_common_start_tie_and_empty(self):
        pairs = [(1,2,'2040','S','A'), (1,2,'2030','S','B')]
        self.assertEqual(common_start_pairs(pairs)[0], [pairs[1]])
        self.assertEqual(common_start_pairs([]), ([], ''))
        self.assertEqual(common_start_pairs([pairs[0]]), ([pairs[0]], ''))

    def test_fingerprint_changes_with_source(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in FILES:
                (root/name).parent.mkdir(parents=True, exist_ok=True)
                (root/name).write_text(name)
            before = source_fingerprint(root)
            self.assertTrue(before['complete'])
            self.assertEqual(before, source_fingerprint(root))
            (root/'manager.py').write_text('modified')
            self.assertNotEqual(before['source_digest'], source_fingerprint(root)['source_digest'])

    def test_fingerprint_missing_fails_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            result = source_fingerprint(folder)
            self.assertFalse(result['complete'])
            self.assertIsNone(result['source_digest'])
            self.assertEqual(result['files_count'], 0)


def row(model, unit, years, scenario='PR_Baseline'):
    return {'modelName':model, 'scenario':scenario, 'unit':unit,
            'variable':'Capacity|Electricity|Wind', 'region':'EU',
            'workspace_code':'world-headed', 'years':years}


class Sprint4IntegrationTests(unittest.TestCase):
    def tearDown(self):
        from resolved_scope import consume_resolved_scope
        consume_resolved_scope()

    def render(self, rows, variable='Capacity|Electricity|Wind'):
        from data_utils import format_time_series_data
        return format_time_series_data(rows, variable, 'EU', 2030, 2050, 'world-headed')

    def test_small_change_headline(self):
        answer = self.render([row('GCAM','GW',{'2030':192.81,'2050':193.11})])
        self.assertIn('(+0.156%)', answer)
        self.assertIn('| 2030 | 192.81 | GW |', answer)
        self.assertIn('| 2050 | 193.11 | GW |', answer)

    def test_ambiguous_unit_rows_retained_no_statistics(self):
        unit = 'billion US$2010/yr OR local currency'
        answer = self.render([row('M1', unit, {'2050':10}), row('M2', unit, {'2050':500})], 'GDP|MER')
        self.assertIn('units are mixed, missing or ambiguous', answer)
        self.assertIn('| 2050 | 10.00 | '+unit+' |', answer)
        self.assertIn('| 2050 | 500.00 | '+unit+' |', answer)
        self.assertNotIn('ranges from', answer)
        self.assertNotIn('median ', answer)

    def test_mixed_unit_compact_table_no_cross_unit_extrema_claim(self):
        from data_utils import DATA_GROUP_DISPLAY_LIMIT, DATA_COMPACT_GROUP_THRESHOLD
        total = max(DATA_GROUP_DISPLAY_LIMIT, DATA_COMPACT_GROUP_THRESHOLD) + 2
        rows = [row('M'+str(i), 'GW' if i%2 else 'MW', {'2050':i+1}) for i in range(total)]
        answer = self.render(rows)
        self.assertIn('Unit: `multiple`', answer)
        self.assertIn('no cross-unit extrema selected', answer)
        self.assertNotIn('highest and lowest values included', answer)
        self.assertNotIn('ranges from', answer)

    def test_ordinary_same_unit_summary_unchanged(self):
        answer = self.render([row('M1','GW',{'2050':10}),row('M2','GW',{'2050':20})])
        self.assertIn('ranges from 10.00', answer)
        self.assertIn('median 15.00', answer)
        self.assertNotIn('units are mixed', answer)

    def test_common_baseline_for_change_question(self):
        from data_utils import _analysis_sentence
        answer = _analysis_sentence('change', [('S','M1',{'2030':10,'2050':20}),
            ('S','M2',{'2040':50,'2050':500}), ('S','M3',{'2030':20,'2050':40})],
            '2050','GW','wind')
        self.assertIn('Change from 2030 to 2050', answer)
        self.assertIn('median +100% across 2 series', answer)
        self.assertIn('1 series with a different starting year excluded', answer)

    def test_model_numeric_label_only_if_catalogued(self):
        import model_aliases as aliases
        with patch.dict(aliases._CATALOGUE_FAMILY_DISPLAY, clear=True), patch.object(aliases, '_CATALOGUE_NUMERIC_NAMES', set()):
            self.assertEqual(aliases.display_model_label('42'), aliases.UNLABELLED_MODEL_LABEL)
            aliases.register_model_display_names(['42', 'GCAM 7.0'])
            self.assertEqual(aliases.display_model_label('42'), '42')
            self.assertEqual(aliases.display_model_label('99'), aliases.UNLABELLED_MODEL_LABEL)
            self.assertEqual(aliases.display_model_label('gcam'), 'GCAM')

    def test_status_exposes_startup_fingerprint(self):
        import fastapi_app
        build = fastapi_app.status_check()['build']
        self.assertTrue(build['complete'])
        self.assertEqual(build, fastapi_app._SOURCE_BUILD)
        self.assertEqual(build['source_digest'], source_fingerprint(Path(fastapi_app.__file__).parent)['source_digest'])


if __name__ == '__main__':
    unittest.main()
