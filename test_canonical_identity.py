"""Regression tests: raw source identity vs presentation labels (Benchmark 500 B-series).

Fixture rows mirror the live cache (cache/_6c67a8088e5e86bc.json, 2026-12-09):
labels, modelIds, resultIds and observations are copied from it. The loaded
records pass through the same label normalization as the runtime, so these
tests reproduce the production failure, not an idealised dataset.
"""
import copy
import math
import unittest

from canonical_identity import (
    SourceIdentityIndex, identity_index, model_version, resolve_model, versions_compatible,
)
from data_utils import data_query
import model_aliases
from model_availability import route_availability
from record_labels import normalize_record_labels
from scientific_binding import Binding, bind_scientific, bind_scientific_resolved, binding_message, scientific_request
from scientific_calculation import calculate_scientific, calculation_message, scientific_metadata

YEARS = ('2020', '2030', '2040', '2050')
# Model catalogue names of the live models cache (models_9f9043a399906284.json).
CATALOGUE = ['GCAM', 'GCAM-PR 5.3', 'GCAM-PR 7.0', 'GCAM-Europe', 'GEMINI-E3', 'GEMINI-E3 7.0', 'GEMINI-E3 EU',
             'ICES-XPS 1.0', 'ICES-XPS 1.1', 'E3ME 6.1', 'E3ME-FTT', 'MUSE', 'TIAM_Grantham', 'TIAM_Grantham 3.2', '42']


def setUpModule():
    global _SAVED
    _SAVED = (dict(model_aliases._CATALOGUE_FAMILY_DISPLAY), set(model_aliases._CATALOGUE_NUMERIC_NAMES))
    model_aliases.register_model_display_names(CATALOGUE)


def tearDownModule():
    model_aliases._CATALOGUE_FAMILY_DISPLAY.clear()
    model_aliases._CATALOGUE_FAMILY_DISPLAY.update(_SAVED[0])
    model_aliases._CATALOGUE_NUMERIC_NAMES.clear()
    model_aliases._CATALOGUE_NUMERIC_NAMES.update(_SAVED[1])


def rec(ws, model, model_id, result_id, scenario, variable, region, unit, values, study='paris-reinforce'):
    return {'modelId': model_id, 'resultId': result_id, 'variable': variable, 'study': study,
            'years': dict(zip(YEARS, values)) if isinstance(values, tuple) else values,
            'modelName': model, 'region': region, 'scenario': scenario, 'unit': unit, 'workspace_code': ws}


def source_rows():
    return [
        # world-headed: raw lowercase codes, none of these modelIds is in the model catalogue.
        rec('world-headed', 'gcam', '42088', '435759', 'PR_Baseline', 'Emissions|CO2', 'World', 'Mt CO2/yr',
            (39429.047, 42663.332, 45961.105, 46979.047)),
        rec('world-headed', 'gcam', '42088', '432408', 'PR_Baseline', 'Final Energy|Liquids', 'EU', 'EJ/yr',
            (20.122063, 17.24155, 16.830715, 16.86847)),
        rec('world-headed', 'gemini_e3', '92994', '471990', 'PR_Baseline', 'Emissions|CO2', 'World', 'Mt CO2/yr',
            (37813.168, 44461.504, 48983.824, 52211.152)),
        rec('world-headed', 'ices', '53244', '483199', 'PR_Baseline', 'GDP|MER', 'IND', 'billion US$2010/yr',
            (3834.0657, 6943.324, 10925.629, 15775.637)),
        rec('world-headed', 'e3me', '63136', '400943', 'PR_Baseline', 'Emissions|CO2', 'World', 'Mt CO2/yr',
            (34415.48, 36934.152, 38756.867, 40392.625)),
        # Other studies: same families, different modelIds and versions.
        rec('net-zero', 'GCAM', '96558', '900001', 'NZ', 'Emissions|CO2', 'World', 'Mt CO2/yr', (1.0, 2.0, 3.0, 4.0), 'diamond'),
        rec('net-zero', 'GCAM-PR 5.3', '85032', '900002', 'NZ', 'Emissions|CO2', 'World', 'Mt CO2/yr',
            {'2010': 1.0, '2050': 2.0}),
        rec('afolu', 'GCAM-PR 7.0', '16635', '900003', 'Cons_All', 'Land Cover', 'World', 'million ha',
            {'2005': 1.0, '2100': 2.0}, 'ndc-aspects'),
        rec('decipher', 'E3ME', '67280', '900004', 'Base', 'Emissions|CO2', 'World', 'Mt CO2/yr', (5.0, 6.0, 7.0, 8.0)),
        rec('decipher', 'E3ME', '67280', '900005', 'Base', 'Emissions|CO2', 'Greece', 'Mt CO2/yr', (5.0, 6.0, 7.0, 8.0)),
        rec('covid-rec', 'GEMINI-E3', '17495', '900006', 'X', 'Emissions|CO2', 'World', 'Mt CO2/yr', (1.0, 1.0, 1.0, 1.0)),
        rec('net-zero', 'Gemini-E3', '78470', '900007', 'X', 'Emissions|CO2', 'World', 'Mt CO2/yr', (1.0, 1.0, 1.0, 1.0)),
        rec('net-zero', 'Gemini-E3', '78470', '900008', 'Y', 'Emissions|CO2', 'World', 'Mt CO2/yr', (1.0, 1.0, 1.0, 1.0)),
        rec('net-zero', 'ICES-XPS 1.0', '93184', '900009', 'X', 'GDP|MER', 'IND', 'billion US$2010/yr', (1.0, 1.0, 1.0, 1.0)),
    ] + [  # make the world-headed lowercase spellings the most common, as in the live cache
        rec('world-headed', 'gcam', '42088', str(800000 + i), 'PR_Baseline', f'Filler|{i}', 'World', 'EJ/yr', (1.0,) * 4)
        for i in range(4)
    ]


def loaded():
    """Capture raw identities, then normalize labels as runtime_context does."""
    rows = source_rows()
    index = SourceIdentityIndex.capture(rows)
    normalize_record_labels(rows)
    return rows, index


def ask(ws, model, scenario, variable, region, unit, question):
    return scientific_request(f'In workspace {ws}, for model {model}, scenario {scenario}, variable {variable}, '
                              f'region {region}, in source unit {unit}: {question}')


QUESTIONS = {
    'value': 'What is the value in 2030?',
    'absolute_change': 'What is the absolute change from 2030 to 2050?',
    'percentage_change': 'What is the percentage change from 2030 to 2050?',
    'direction': 'Does the value increase, decrease or stay unchanged between 2030 and 2050?',
    'maximum': 'What is the maximum reported value between 2030 and 2050, inclusive?',
}
CO2 = ('PR_Baseline', 'Emissions|CO2', 'World', 'Mt CO2/yr')


class ReproducesLoadedLabelsTests(unittest.TestCase):
    def test_presentation_labels_seen_by_users(self):
        # What the legacy answers show for the raw world-headed codes.
        self.assertEqual([model_aliases.display_model_label(m) for m in ('gcam', 'gemini_e3', 'ices', 'e3me')],
                         ['GCAM', 'GEMINI-E3', 'ICES-XPS', 'E3ME'])

    def test_normalization_never_merges_model_labels_across_model_ids(self):
        rows, _ = loaded()
        by_id = {r['resultId']: r['modelName'] for r in rows}
        # Sprint 1A production failure: the net-zero GCAM (96558) was relabelled
        # as world-headed 'gcam' (42088), 'e3me' as decipher's 'E3ME' (67280).
        self.assertEqual(by_id['900001'], 'GCAM')
        self.assertEqual(by_id['400943'], 'e3me')
        self.assertEqual(by_id['900006'], 'GEMINI-E3')
        self.assertEqual(by_id['900007'], 'Gemini-E3')

    def test_old_exact_binding_fails_on_presentation_labels(self):
        rows, _ = loaded()
        for model in ('GCAM', 'GEMINI-E3', 'ICES-XPS'):
            self.assertEqual(bind_scientific(ask('world-headed', model, *CO2, QUESTIONS['value']), rows).status, 'no_match')


class ScientificBSeriesTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.index = loaded()

    def run_all(self, ws, model, scope):
        out = {}
        for op, question in QUESTIONS.items():
            request = ask(ws, model, *scope, question)
            binding = bind_scientific_resolved(request, self.index)
            out[op] = (request, binding, calculate_scientific(request, binding))
        return out

    def test_b326_b330_gcam_co2(self):
        results = self.run_all('world-headed', 'GCAM', CO2)
        for op, (_, binding, calc) in results.items():
            with self.subTest(op=op):
                self.assertEqual(binding.status, 'bound')
                self.assertEqual(calc.status, 'ok')
                self.assertEqual(binding.identity['modelName'], 'gcam')
                self.assertEqual(binding.identity['modelId'], '42088')
                self.assertEqual(binding.identity['resultId'], '435759')
                self.assertIn('case_variant_of_source_label', binding.identity['resolution']['modelName'])
        self.assertEqual(results['value'][2].value, 42663.332)
        self.assertEqual(results['absolute_change'][2].value, 46979.047 - 42663.332)
        self.assertEqual(results['direction'][2].value, 'increase')
        self.assertEqual((results['maximum'][2].value, results['maximum'][2].years), (46979.047, (2050,)))

    def test_b341_b345_gemini_co2_by_curated_alias(self):
        for op, (_, binding, calc) in self.run_all('world-headed', 'GEMINI-E3', CO2).items():
            with self.subTest(op=op):
                self.assertEqual((binding.status, calc.status), ('bound', 'ok'))
                self.assertEqual((binding.identity['modelName'], binding.identity['modelId']), ('gemini_e3', '92994'))
                self.assertEqual(binding.identity['resolution']['modelName'], 'curated_alias')

    def test_b346_b350_gcam_liquids(self):
        results = self.run_all('world-headed', 'GCAM', ('PR_Baseline', 'Final Energy|Liquids', 'EU', 'EJ/yr'))
        for op, (_, binding, calc) in results.items():
            with self.subTest(op=op):
                self.assertEqual((binding.status, calc.status), ('bound', 'ok'))
                self.assertEqual(binding.identity['resultId'], '432408')
        self.assertEqual(results['direction'][2].value, 'decrease')

    def test_b356_b360_ices_presentation_label_is_not_bound(self):
        scope = ('PR_Baseline', 'GDP|MER', 'IND', 'billion US$2010/yr')
        for op, (request, binding, calc) in self.run_all('world-headed', 'ICES-XPS', scope).items():
            with self.subTest(op=op):
                self.assertEqual(binding.status, 'unverified_mapping')
                self.assertIsNone(binding.row)
                self.assertEqual(calc.status, 'unverified_mapping')
                self.assertIsNone(calc.value)
                text = calculation_message(request, binding, calc)
                self.assertIn('No calculation was performed', text)
                self.assertIn('No wider scope was tried', text)
                self.assertIn('ices (modelId 53244; presentation_label_only)', text)
        # The exact source label binds; the mapping question is the user's to settle.
        request = ask('world-headed', 'ices', *scope, QUESTIONS['value'])
        binding = bind_scientific_resolved(request, self.index)
        self.assertEqual((binding.status, calculate_scientific(request, binding).value), ('bound', 6943.324))

    def test_explicit_verified_mapping_is_the_only_way_to_bind_ices_xps(self):
        entry = {'workspace_code': 'world-headed', 'label': 'ICES-XPS', 'source_model_name': 'ices',
                 'source_model_id': '53244', 'evidence': 'test fixture'}
        self.assertEqual(resolve_model(self.index, 'world-headed', 'ICES-XPS', identity_map=[entry]).method, 'explicit_mapping')
        wrong_id = {**entry, 'source_model_id': '93184'}
        self.assertEqual(resolve_model(self.index, 'world-headed', 'ICES-XPS', identity_map=[wrong_id]).status, 'unverified_mapping')
        other_ws = {**entry, 'workspace_code': 'net-zero'}
        self.assertEqual(resolve_model(self.index, 'world-headed', 'ICES-XPS', identity_map=[other_ws]).status, 'unverified_mapping')

    def test_e3me_binds_its_own_source_model_not_the_relabelled_one(self):
        request = ask('world-headed', 'E3ME', *CO2, QUESTIONS['value'])
        binding = bind_scientific_resolved(request, self.index)
        self.assertEqual((binding.identity['modelName'], binding.identity['modelId']), ('e3me', '63136'))
        self.assertEqual(calculate_scientific(request, binding).value, 36934.152)

    def test_workspace_is_never_widened(self):
        # 'gcam' in net-zero is the net-zero GCAM (96558), never world-headed's 42088.
        resolution = resolve_model(self.index, 'net-zero', 'gcam')
        self.assertEqual((resolution.model_name, resolution.model_ids), ('GCAM', ('96558',)))
        request = ask('net-zero', 'GCAM', *CO2, QUESTIONS['value'])
        self.assertEqual(bind_scientific_resolved(request, self.index).status, 'no_match')
        request = ask('decipher', 'GCAM', 'Base', 'Emissions|CO2', 'World', 'Mt CO2/yr', QUESTIONS['value'])
        self.assertEqual(bind_scientific_resolved(request, self.index).detail['model_resolution']['status'], 'unknown_model')

    def test_scenario_variable_region_never_widened(self):
        for field, value in (('scenario', 'Baseline'), ('variable', 'Emissions|CO2|Energy'), ('region', 'WORLD'), ('region', 'EU')):
            scope = dict(zip(('scenario', 'variable', 'region', 'unit'), CO2))
            scope[field] = value
            request = ask('world-headed', 'GCAM', scope['scenario'], scope['variable'], scope['region'], scope['unit'], QUESTIONS['value'])
            with self.subTest(field=field, value=value):
                binding = bind_scientific_resolved(request, self.index)
                self.assertEqual(binding.status, 'no_match')
                self.assertEqual(binding.detail['first_unmatched_dimension'], field)


class IdentitySafetyTests(unittest.TestCase):
    def index(self, rows):
        return SourceIdentityIndex.capture(rows)

    def base(self, **overrides):
        row = rec('ws', 'M', '1', '10', 'S', 'V', 'R', 'EJ/yr', (1.0, 2.0, 3.0, 4.0))
        row.update(overrides)
        return row

    def test_ambiguous_case_variants(self):
        index = self.index([self.base(modelName='GCAM'), self.base(modelName='gcam', modelId='2')])
        resolution = resolve_model(index, 'ws', 'Gcam')
        self.assertEqual(resolution.status, 'ambiguous_model')
        self.assertEqual(len(resolution.candidates), 2)
        request = ask('ws', 'Gcam', 'S', 'V', 'R', 'EJ/yr', QUESTIONS['value'])
        binding = bind_scientific_resolved(request, index)
        self.assertEqual(binding.status, 'ambiguous')
        self.assertIn('does not resolve to exactly one source model', binding_message(request.intent, binding))
        # An exact source label is never ambiguous.
        self.assertEqual(resolve_model(index, 'ws', 'gcam').model_name, 'gcam')

    def test_one_label_with_two_model_ids_is_rejected(self):
        index = self.index([self.base(), self.base(modelId='2', resultId='11', scenario='T')])
        self.assertEqual(resolve_model(index, 'ws', 'M').status, 'model_id_conflict')
        self.assertEqual(bind_scientific_resolved(ask('ws', 'M', 'S', 'V', 'R', 'EJ/yr', QUESTIONS['value']), index).status, 'ambiguous')

    def test_incorrect_versions_are_never_selected(self):
        index = self.index([self.base(modelName='GCAM-PR 5.3'), self.base(modelName='ICES-XPS 1.0', modelId='3')])
        for requested, candidate in (('GCAM-PR 7.0', 'GCAM-PR 5.3'), ('ICES-XPS 1.1', 'ICES-XPS 1.0'), ('GCAM-PR', 'GCAM-PR 5.3')):
            with self.subTest(requested=requested):
                resolution = resolve_model(index, 'ws', requested)
                self.assertEqual(resolution.status, 'unverified_mapping')
                self.assertEqual([c['source_model_name'] for c in resolution.candidates], [candidate])
                binding = bind_scientific_resolved(ask('ws', requested, 'S', 'V', 'R', 'EJ/yr', QUESTIONS['value']), index)
                self.assertIsNone(binding.row)
        self.assertFalse(versions_compatible('GCAM-PR 7.0', 'GCAM-PR 5.3'))
        self.assertFalse(versions_compatible('GCAM 7.0', 'gcam'))
        self.assertTrue(versions_compatible('GCAM 7.0', 'GCAM 7_0'))
        self.assertTrue(versions_compatible('GCAM', 'gcam'))
        self.assertEqual((model_version('GEMINI-E3'), model_version('REMIND-MAgPIE 3.2-4.6')), ('', '3.2.4.6'))

    def test_mixed_units_bind_only_the_requested_source_unit(self):
        index = self.index([self.base(unit='EJ/yr'), self.base(unit='PJ/yr', resultId='11', years={'2030': 5000.0})])
        request = ask('ws', 'M', 'S', 'V', 'R', 'PJ/yr', QUESTIONS['value'])
        binding = bind_scientific_resolved(request, index)
        calc = calculate_scientific(request, binding)
        self.assertEqual((binding.identity['unit'], calc.value), ('PJ/yr', 5000.0))
        self.assertIn('Value in 2030: 5000 PJ/yr.', calculation_message(request, binding, calc))
        missing = bind_scientific_resolved(ask('ws', 'M', 'S', 'V', 'R', 'TWh/yr', QUESTIONS['value']), index)
        self.assertEqual((missing.status, missing.detail['available_source_values']), ('no_match', ['EJ/yr', 'PJ/yr']))

    def test_unit_presentation_label_reports_exact_source_unit(self):
        rows = [self.base(unit='EJ/Yr'), self.base(unit='EJ/yr', modelName='Other', resultId='11'),
                self.base(unit='EJ/yr', modelName='Other2', resultId='12')]
        index = self.index(rows)
        normalize_record_labels(rows)
        request = ask('ws', 'M', 'S', 'V', 'R', 'EJ/yr', QUESTIONS['value'])
        binding = bind_scientific_resolved(request, index)
        self.assertEqual(binding.identity['unit'], 'EJ/Yr')
        self.assertEqual(binding.identity['resolution']['unit'], 'runtime_presentation_label')
        self.assertIn('2 EJ/Yr', calculation_message(request, binding, calculate_scientific(request, binding)))

    def test_two_source_units_of_one_series_stay_distinct(self):
        # Merging 'EJ/Yr' into 'EJ/yr' would make two series of one identity
        # indistinguishable, so normalization keeps both spellings.
        rows = [self.base(unit='EJ/Yr'), self.base(unit='EJ/yr', resultId='11'), self.base(unit='EJ/yr', resultId='12', scenario='T')]
        index = self.index(rows)
        skipped = []
        normalize_record_labels(rows, skipped)
        self.assertEqual(skipped, [{'field': 'unit', 'kept_separate': ['EJ/yr', 'EJ/Yr']}])
        self.assertEqual(rows[0]['unit'], 'EJ/Yr')
        for unit, result_id in (('EJ/yr', '11'), ('EJ/Yr', '10')):
            binding = bind_scientific_resolved(ask('ws', 'M', 'S', 'V', 'R', unit, QUESTIONS['value']), index)
            self.assertEqual((binding.status, binding.identity['resultId'], binding.identity['unit']), ('bound', result_id, unit))

    def test_duplicate_series_rejected(self):
        index = self.index([self.base(), self.base(resultId='11')])
        binding = bind_scientific_resolved(ask('ws', 'M', 'S', 'V', 'R', 'EJ/yr', QUESTIONS['value']), index)
        self.assertEqual((binding.status, binding.detail['matched_series_count']), ('ambiguous', 2))

    def test_missing_null_only_and_non_numeric_observations(self):
        for years in ({'2020': 1.0}, {'2030': None}, {'2030': float('nan')}, {'2030': '5'}, {'2030': True}, {}):
            with self.subTest(years=years):
                index = self.index([self.base(years=years)])
                self.assertEqual(bind_scientific_resolved(ask('ws', 'M', 'S', 'V', 'R', 'EJ/yr', QUESTIONS['value']), index).status, 'missing_year')
        index = self.index([self.base(years={'2030': None, '2040': None, '2050': None})])
        self.assertEqual(bind_scientific_resolved(ask('ws', 'M', 'S', 'V', 'R', 'EJ/yr', QUESTIONS['maximum']), index).status, 'missing_year')

    def test_zero_and_negative_observations_preserved(self):
        index = self.index([self.base(years={'2030': 0.0, '2040': -7.5, '2050': -0.0})])
        request = ask('ws', 'M', 'S', 'V', 'R', 'EJ/yr', QUESTIONS['value'])
        self.assertEqual(calculate_scientific(request, bind_scientific_resolved(request, index)).value, 0.0)
        request = ask('ws', 'M', 'S', 'V', 'R', 'EJ/yr', QUESTIONS['maximum'])
        calc = calculate_scientific(request, bind_scientific_resolved(request, index))
        self.assertEqual((calc.value, calc.years, len(calc.observations)), (0.0, (2030, 2050), 3))
        request = ask('ws', 'M', 'S', 'V', 'R', 'EJ/yr', QUESTIONS['percentage_change'])
        self.assertEqual(calculate_scientific(request, bind_scientific_resolved(request, index)).status, 'zero_baseline')

    def test_negative_controls_preserved(self):
        rows, index = loaded()
        for model in ('BENCHMARK_NONEXISTENT_MODEL_500_3', 'GCAM*', 'GEMINI-E3 7.0', 'gcam7'):
            request = ask('world-headed', model, *CO2, QUESTIONS['value'])
            if request is None:
                continue
            binding = bind_scientific_resolved(request, index)
            calc = calculate_scientific(request, binding)
            text = calculation_message(request, binding, calc)
            with self.subTest(model=model):
                self.assertNotEqual(binding.status, 'bound')
                self.assertIsNone(calc.value)
                self.assertIn('No calculation was performed.', text)
                self.assertIn('No wider scope was tried.', text)
        reversed_range = ask('world-headed', 'GCAM', *CO2, 'What is the absolute change from 2050 to 2030?')
        self.assertEqual(bind_scientific_resolved(reversed_range, index).status, 'invalid_range')
        for field in ('workspace', 'scenario', 'variable', 'region', 'unit'):
            values = dict(zip(('scenario', 'variable', 'region', 'unit'), CO2), workspace='world-headed')
            values[field] = 'BENCHMARK_NONEXISTENT'
            request = ask(values['workspace'], 'GCAM', values['scenario'], values['variable'], values['region'], values['unit'], QUESTIONS['value'])
            with self.subTest(field=field):
                self.assertEqual(bind_scientific_resolved(request, index).status, 'no_match')

    def test_unavailable_index(self):
        request = ask('ws', 'M', 'S', 'V', 'R', 'EJ/yr', QUESTIONS['value'])
        self.assertEqual(bind_scientific_resolved(request, None).status, 'source_unavailable')

    def test_lazy_index_is_labelled_as_post_normalization(self):
        rows, _ = loaded()
        index = identity_index({'ts': rows})
        self.assertFalse(index.captured_before_normalization)
        request = ask('world-headed', 'GCAM', *CO2, QUESTIONS['value'])
        binding = bind_scientific_resolved(request, index)
        meta = scientific_metadata(request, binding, calculate_scientific(request, binding), operation='value')
        self.assertIn('Source labels were read after runtime label normalization, not as originally received.', meta['limitations'])


class ScientificMetadataTests(unittest.TestCase):
    def test_structured_fields_and_no_verification_claim(self):
        rows, index = loaded()
        request = ask('world-headed', 'GCAM', *CO2, QUESTIONS['percentage_change'])
        binding = bind_scientific_resolved(request, index)
        calc = calculate_scientific(request, binding)
        meta = scientific_metadata(request, binding, calc, operation='percentage_change', cache={'results_sha256': 'x'})
        self.assertEqual(meta['requested_scope']['modelName'], 'GCAM')
        self.assertEqual(meta['resolved_source_identity']['modelName'], 'gcam')
        self.assertNotIn('runtime_scope', meta['resolved_source_identity'])
        self.assertEqual((meta['binding_status'], meta['calculation_status']), ('bound', 'ok'))
        self.assertEqual(meta['input_observations'], [{'year': 2030, 'value': 42663.332}, {'year': 2050, 'value': 46979.047}])
        self.assertEqual(meta['source_unit'], 'Mt CO2/yr')
        self.assertEqual(meta['result']['unit'], '%')
        self.assertTrue(math.isclose(meta['result']['value'], (46979.047 - 42663.332) / 42663.332 * 100))
        self.assertIn('(end minus start) / start', meta['calculation_method'])
        self.assertEqual(meta['cache_identity'], {'results_sha256': 'x'})
        self.assertFalse(meta['provenance']['independent_source_verification'])
        self.assertTrue(any('case_variant_of_source_label' in item for item in meta['limitations']))

    def test_failure_metadata(self):
        _, index = loaded()
        request = ask('world-headed', 'ICES-XPS', 'PR_Baseline', 'GDP|MER', 'IND', 'billion US$2010/yr', QUESTIONS['value'])
        binding = bind_scientific_resolved(request, index)
        meta = scientific_metadata(request, binding, calculate_scientific(request, binding), operation='value')
        self.assertIsNone(meta['result'])
        self.assertIsNone(meta['resolved_source_identity'])
        self.assertEqual(meta['binding_detail']['model_resolution']['candidates'][0]['source_model_name'], 'ices')
        self.assertIn('No calculation was performed; no wider scope was tried.', meta['limitations'])


class ManagerAndApiTests(unittest.TestCase):
    def manager(self, rows, index):
        import test_model_availability_manager as availability
        mgr = availability.ManagerAvailabilityTests().manager()
        mgr.shared_resources = {'ts': rows, 'source_identity': index}
        return mgr

    def test_scientific_route_metadata_and_provenance(self):
        from fastapi_app import _build_data_provenance, _manager_response_entities
        rows, index = loaded()
        mgr = self.manager(rows, index)
        mgr.agents = {}
        query = ('In workspace world-headed, for model GCAM, scenario PR_Baseline, variable Emissions|CO2, '
                 'region World, in source unit Mt CO2/yr: What is the value in 2030?')
        answer = mgr.route_query(query, [])
        self.assertIn('Value in 2030: 42663.332 Mt CO2/yr.', answer)
        self.assertIn('Resolved source series: workspace_code=world-headed; modelName=gcam;', answer)
        self.assertIn('modelName by case_variant_of_source_label', answer)
        route = mgr.last_route_decision
        self.assertEqual(route['agent'], 'scientific_calculation')
        self.assertEqual(route['scientific']['resolved_source_identity']['modelId'], '42088')
        self.assertEqual(_manager_response_entities(mgr), {})
        provenance = _build_data_provenance(mgr.shared_resources, {}, answer, route)
        self.assertEqual(provenance['selected_filters'], {
            'workspace_code': 'world-headed', 'model': 'GCAM', 'scenario': 'PR_Baseline',
            'variable': 'Emissions|CO2', 'region': 'World', 'unit': 'Mt CO2/yr', 'years': '2030'})
        self.assertEqual(provenance['matched_record_count'], 1)
        self.assertFalse(provenance['independent_source_verification'])
        self.assertIn('Source series', [row['label'] for row in provenance['display_rows']])

    def test_b111_availability_resolves_case_variant(self):
        from fastapi_app import _build_data_provenance
        rows, index = loaded()
        mgr = self.manager(rows, index)
        text = 'In workspace world-headed, Which variables are available across all source units for model GCAM?'
        answer = route_availability(mgr, text, [], model_allowed=lambda _: True)
        meta = mgr.last_route_decision['availability']
        self.assertEqual(meta['status'], 'ok')
        self.assertIn('Emissions|CO2', meta['options'])
        self.assertIn('Final Energy|Liquids', meta['options'])
        self.assertNotIn('GDP|MER', meta['options'])
        self.assertEqual(meta['matched_rows'], 6)
        self.assertEqual(meta['model_resolution']['source_model_name'], 'gcam')
        self.assertIn('matched to source model gcam (modelId 42088) by case_variant_of_source_label', answer)
        provenance = _build_data_provenance(mgr.shared_resources, meta['filters'], answer, mgr.last_route_decision)
        self.assertEqual(provenance['finite_record_count'], 6)
        self.assertIn('Source model', [row['label'] for row in provenance['display_rows']])

    def test_availability_presentation_only_label_stays_no_data(self):
        rows, index = loaded()
        mgr = self.manager(rows, index)
        text = 'In workspace world-headed, Which variables are available across all source units for model ICES-XPS?'
        answer = route_availability(mgr, text, [], model_allowed=lambda _: True)
        meta = mgr.last_route_decision['availability']
        self.assertEqual((meta['status'], meta['matched_rows']), ('no_data', 0))
        self.assertEqual(meta['model_resolution']['status'], 'unverified_mapping')
        self.assertIn('source models not used: ices', answer)

    def test_availability_never_widens_workspace(self):
        rows, index = loaded()
        mgr = self.manager(rows, index)
        text = 'In workspace decipher, Which variables are available across all source units for model GCAM?'
        route_availability(mgr, text, [], model_allowed=lambda _: True)
        self.assertEqual(mgr.last_route_decision['availability']['status'], 'no_data')


class LegacyVersionSubstitutionTests(unittest.TestCase):
    def test_b144_years_never_come_from_another_version(self):
        rows, _ = loaded()
        answer = data_query(
            'Within the net-zero study, can you list the years actually reported by GCAM-PR 7.0, rather than all catalogue entries?',
            [], rows, forced_entities={'model': 'GCAM-PR 7.0', 'workspace_code': 'net-zero'},
        )
        # Before: "span 2010–2050 (2 distinct years)" from GCAM-PR 5.3.
        self.assertNotIn('2010', answer)
        self.assertIn('No reported years are available for the requested scope', answer)

    def test_unversioned_family_request_still_resolves(self):
        rows, _ = loaded()
        answer = data_query(
            'Within the net-zero study, can you list the years actually reported by GCAM-PR 5.3?',
            [], copy.deepcopy(rows), forced_entities={'model': 'GCAM-PR 5.3', 'workspace_code': 'net-zero'},
        )
        self.assertIn('2010', answer)


if __name__ == '__main__':
    unittest.main()
