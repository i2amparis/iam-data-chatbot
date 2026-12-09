"""Source identity in legacy retrieval and label normalization (Sprint 1B).

Fixtures copy labels, modelIds and values from the live cache
(cache/_6c67a8088e5e86bc.json, 2026-12-09) where a case reproduces a defect.
"""
import copy
import unittest

import model_aliases
from canonical_identity import (
    SourceIdentityIndex, ambiguous_display_label, display_label_sources, resolve_model, versions_compatible,
)
from data_utils import data_query
from record_labels import normalize_record_labels

CATALOGUE = ['GCAM', 'GCAM-PR 5.3', 'GCAM-PR 7.0', 'GEMINI-E3', 'GEMINI-E3 7.0', 'ICES-XPS 1.0', 'ICES-XPS 1.1',
             'E3ME 6.1', 'E3ME-FTT', 'MUSE', 'TIAM_Grantham', 'TIAM_Grantham 3.2']


def setUpModule():
    global _SAVED
    _SAVED = (dict(model_aliases._CATALOGUE_FAMILY_DISPLAY), set(model_aliases._CATALOGUE_NUMERIC_NAMES))
    model_aliases.register_model_display_names(CATALOGUE)


def tearDownModule():
    model_aliases._CATALOGUE_FAMILY_DISPLAY.clear()
    model_aliases._CATALOGUE_FAMILY_DISPLAY.update(_SAVED[0])
    model_aliases._CATALOGUE_NUMERIC_NAMES.clear()
    model_aliases._CATALOGUE_NUMERIC_NAMES.update(_SAVED[1])


def rec(ws, model, model_id, result_id, scenario='S', variable='Emissions|CO2', region='World',
        unit='Mt CO2/yr', years=None):
    return {'workspace_code': ws, 'modelName': model, 'modelId': model_id, 'resultId': result_id,
            'scenario': scenario, 'variable': variable, 'region': region, 'unit': unit,
            'years': years if years is not None else {'2030': 1.0}, 'study': 's'}


def live_like():
    return [
        rec('world-headed', 'gcam', '42088', '435759', 'PR_Baseline', years={'2030': 42663.332, '2050': 46979.047}),
        rec('net-zero', 'GCAM', '96558', '900001', 'PR_Baseline', years={'2030': 1.0, '2050': 2.0}),
        rec('world-headed', 'muse', '62625', '534767', 'baseline', years={'2030': 35890.7, '2050': 31447.7}),
        rec('post-glasgow', 'MUSE', '99545', '900002', 'baseline', years={'2030': 7.0, '2050': 8.0}),
        rec('eu-headed', 'MUSE', '99545', '900003', 'baseline', years={'2030': 9.0, '2050': 9.5}),
        rec('world-headed', 'e3me', '63136', '400943', 'PR_Baseline', years={'2030': 36934.152}),
        rec('decipher', 'E3ME', '67280', '900004', 'PR_Baseline', years={'2030': 5.0}),
        rec('decipher', 'E3ME', '67280', '900005', 'X', years={'2030': 5.0}),
        rec('world-headed', 'gemini_e3', '92994', '471990', 'PR_Baseline', years={'2030': 44461.504}),
        rec('net-zero', 'Gemini-E3', '78470', '900006', 'X'), rec('net-zero', 'Gemini-E3', '78470', '900007', 'Y'),
        rec('covid-rec', 'GEMINI-E3', '17495', '900008', 'X'),
        rec('net-zero', 'GCAM-PR 5.3', '85032', '900009', 'NZ'),
        rec('afolu', 'GCAM-PR 7.0', '16635', '900010', 'Cons_All'),
    ]


class NormalizationIdentityTests(unittest.TestCase):
    def test_1_same_display_name_distinct_source_ids(self):
        rows = live_like()
        index = SourceIdentityIndex.capture(rows)
        normalize_record_labels(rows)
        pairs = {(r['modelName'], r['modelId']) for r in rows}
        self.assertIn(('GCAM', '96558'), pairs)
        self.assertIn(('gcam', '42088'), pairs)
        self.assertEqual({model_aliases.display_model_label(m) for m in ('GCAM', 'gcam')}, {'GCAM'})
        several = index.summary()['display_names_with_several_source_models']
        self.assertEqual(several['GCAM'], ['GCAM (96558)', 'gcam (42088)'])
        self.assertEqual(several['GEMINI-E3'], ['GEMINI-E3 (17495)', 'Gemini-E3 (78470)', 'gemini_e3 (92994)'])

    def test_2_same_model_name_in_different_workspaces(self):
        rows = live_like()
        index = SourceIdentityIndex.capture(rows)
        for ws in ('post-glasgow', 'eu-headed'):
            resolution = resolve_model(index, ws, 'MUSE')
            self.assertEqual((resolution.model_name, resolution.model_ids), ('MUSE', ('99545',)))
            self.assertEqual({s.workspace_code for s in index.rows(ws, 'MUSE')}, {ws})
        self.assertEqual(resolve_model(index, 'world-headed', 'MUSE').model_ids, ('62625',))

    def test_3_case_only_variants_merge_only_within_one_source_id(self):
        distinct = [rec('a', 'GCAM', '1', '1'), rec('b', 'gcam', '2', '2'), rec('b', 'gcam', '2', '3', 'T')]
        normalize_record_labels(distinct)
        self.assertEqual([r['modelName'] for r in distinct], ['GCAM', 'gcam', 'gcam'])
        same = [rec('a', 'Gemini-E3', '7', '1'), rec('a', 'GEMINI-E3', '7', '2', 'T'), rec('b', 'GEMINI-E3', '7', '3')]
        normalize_record_labels(same)
        self.assertEqual({r['modelName'] for r in same}, {'GEMINI-E3'})

    def test_4_distinct_versions_never_merged_or_substituted(self):
        rows = live_like()
        index = SourceIdentityIndex.capture(rows)
        normalize_record_labels(rows)
        self.assertIn('GCAM-PR 5.3', {r['modelName'] for r in rows})
        self.assertIn('GCAM-PR 7.0', {r['modelName'] for r in rows})
        self.assertEqual(resolve_model(index, 'net-zero', 'GCAM-PR 7.0').status, 'unverified_mapping')
        self.assertFalse(versions_compatible('ICES-XPS 1.1', 'ICES-XPS 1.0'))
        self.assertFalse(versions_compatible('GCAM 7.0', 'GCAM'))

    def test_6_model_counts_before_and_after_normalization(self):
        rows = live_like()
        before = {(r['modelName'], r['modelId']) for r in rows}
        normalize_record_labels(rows)
        after_names = {r['modelName'] for r in rows}
        self.assertEqual(len(after_names), len({i for _, i in before}))
        self.assertEqual({(r['modelName'], r['modelId']) for r in rows}, before)
        summary = SourceIdentityIndex.capture(rows).summary()
        self.assertEqual(summary['source_models'], len(before))
        self.assertEqual(summary['source_model_workspace_pairs'], 12)
        self.assertLess(summary['display_model_names'], summary['source_models'])

    def test_7_normalization_never_creates_duplicate_series(self):
        # decipher, modelId 67280: 'Interest rate' 0.2 and 'Interest Rate' 0.002, both in '%'.
        rows = [rec('decipher', 'E3ME', '67280', '1052732', 'NDC', 'Interest rate', 'Rest of World', '%', {'2030': 0.2}),
                rec('decipher', 'E3ME', '67280', '1038126', 'NDC', 'Interest Rate', 'Rest of World', '%', {'2030': 0.002}),
                rec('decipher', 'E3ME', '67280', '1038127', 'NDC', 'Interest Rate', 'Japan', '%', {'2030': 0.002})]
        skipped = []
        normalize_record_labels(rows, skipped)
        self.assertEqual([r['variable'] for r in rows], ['Interest rate', 'Interest Rate', 'Interest Rate'])
        self.assertEqual(skipped, [{'field': 'variable', 'kept_separate': ['Interest Rate', 'Interest rate']}])
        # eu-headed TIAM: a whitespace variant is a distinct upload (2050 differs).
        rows = [rec('eu-headed', 'TIAM_Grantham 3.2', '87173', '138543', 'PR_WWH_CP', 'Final Energy |Other Sector|Gases', 'EU', 'EJ/yr', {'2050': 0.4912982409}),
                rec('eu-headed', 'TIAM_Grantham 3.2', '87173', '138567', 'PR_WWH_CP', 'Final Energy|Other Sector|Gases', 'EU', 'EJ/yr', {'2050': 1.4791031189})]
        normalize_record_labels(rows)
        self.assertEqual(rows[0]['variable'], 'Final Energy |Other Sector|Gases')
        # Merges that join no series still happen.
        rows = [rec('w', 'M', '1', '1', region='WORLD'), rec('w', 'M', '1', '2', region='World', scenario='T'),
                rec('w', 'M', '1', '3', region='World', scenario='U'),
                rec('w', 'M', '1', '4', variable='Emissions | CO2', scenario='V')]
        normalize_record_labels(rows)
        self.assertEqual({r['region'] for r in rows}, {'World'})
        self.assertEqual(rows[3]['variable'], 'Emissions|CO2')

    def test_8_values_and_source_units_preserved(self):
        rows = [rec('w', 'M', '1', '1', unit='EJ/Yr', years={'2030': -0.0, '2040': 0.0, '2050': -3.5}),
                rec('w', 'M', '1', '2', unit='EJ/yr', scenario='T'), rec('w', 'M', '1', '3', unit='EJ/yr', scenario='U')]
        before = copy.deepcopy([r['years'] for r in rows])
        index = SourceIdentityIndex.capture(rows)
        normalize_record_labels(rows)
        self.assertEqual([r['years'] for r in rows], before)
        self.assertEqual(rows[0]['unit'], 'EJ/yr')  # presentation spelling: merging joins no series here
        self.assertEqual(index.rows('w', 'M')[0].unit, 'EJ/Yr')  # source unit kept in the index


class LegacyRetrievalIdentityTests(unittest.TestCase):
    ENTITIES = {'variable': 'Emissions|CO2', 'region': 'World', 'start_year': 2030, 'end_year': 2030}

    def rows(self):
        rows = live_like()
        normalize_record_labels(rows)
        return rows

    def test_5_ambiguous_display_label_asks_for_a_study(self):
        rows = self.rows()
        sources = ambiguous_display_label(rows, 'GCAM')
        self.assertEqual(sources, [('net-zero', 'GCAM', '96558'), ('world-headed', 'gcam', '42088')])
        answer = data_query('Emissions|CO2 for World in 2030 from GCAM', [], rows,
                            forced_entities={**self.ENTITIES, 'model': 'GCAM'})
        self.assertIn('refers to more than one source model', answer)
        self.assertIn('`gcam` (source modelId 42088)', answer)
        self.assertIn('`GCAM` (source modelId 96558)', answer)
        self.assertNotIn('42,663', answer)
        self.assertEqual(ambiguous_display_label(rows, 'GCAM-PR 7.0'), [])
        self.assertEqual(display_label_sources(rows, 'ICES-XPS'), [])

    def test_10_no_cross_workspace_aggregation(self):
        rows = self.rows()
        answer = data_query('Emissions|CO2 for World in 2030 from MUSE', [], rows,
                            forced_entities={**self.ENTITIES, 'model': 'MUSE', 'scenario': 'baseline'})
        self.assertIn('refers to more than one source model', answer)
        scoped = data_query('Emissions|CO2 for World in 2030 from MUSE', [], rows,
                            forced_entities={**self.ENTITIES, 'model': 'MUSE', 'scenario': 'baseline',
                                             'workspace_code': 'world-headed'})
        self.assertIn('35,891', scoped)
        self.assertNotIn('9.00', scoped)
        self.assertNotIn('7.00', scoped)
        scoped = data_query('Emissions|CO2 for World in 2030 from MUSE', [], rows,
                            forced_entities={**self.ENTITIES, 'model': 'MUSE', 'scenario': 'baseline',
                                             'workspace_code': 'post-glasgow'})
        self.assertIn('7.00', scoped)
        self.assertNotIn('35,891', scoped)

    def test_exact_raw_label_is_not_ambiguous_within_a_study(self):
        rows = self.rows()
        answer = data_query('Emissions|CO2 for World in 2030 from gcam', [], rows,
                            forced_entities={**self.ENTITIES, 'model': 'gcam', 'workspace_code': 'world-headed'})
        self.assertIn('42,663', answer)

    def test_7_conflicting_duplicate_series_are_not_silently_resolved(self):
        rows = [rec('ws', 'M', '1', '1', years={'2030': 1.0}), rec('ws', 'M', '1', '2', years={'2030': 2.0}),
                rec('ws', 'M', '1', '3', 'T', years={'2030': 3.0})]
        answer = data_query('Emissions|CO2 for World in 2030', [], rows,
                            forced_entities={**self.ENTITIES, 'workspace_code': 'ws'})
        self.assertIn('distinct source series share the same model, scenario and unit label', answer)
        self.assertNotIn('1.00', answer)
        self.assertNotIn('2.00', answer)
        self.assertIn('3.00', answer)

    def test_7_identical_duplicate_series_still_shown(self):
        rows = [rec('ws', 'M', '1', '1', years={'2030': 4.0}), rec('ws', 'M', '1', '2', years={'2030': 4.0})]
        answer = data_query('Emissions|CO2 for World in 2030', [], rows,
                            forced_entities={**self.ENTITIES, 'workspace_code': 'ws'})
        self.assertIn('4.00', answer)
        self.assertNotIn('distinct source series share', answer)


class PlotPathIdentityTests(unittest.TestCase):
    def test_plot_entry_points_ask_instead_of_choosing_a_source_model(self):
        from simple_plotter import simple_plot_query_with_entities
        rows = live_like()
        normalize_record_labels(rows)
        answer = simple_plot_query_with_entities(
            'plot Emissions|CO2 for World from GCAM', [], rows,
            {'model': 'GCAM', 'variable': 'Emissions|CO2', 'region': 'World'})
        self.assertIn('refers to more than one source model', answer)
        self.assertNotIn('data:image', answer)


if __name__ == '__main__':
    unittest.main()
