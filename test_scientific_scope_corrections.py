"""Pre-meeting corrections (2026-12-09) for defects confirmed in Sprint 1C.

D1 free-text availability that names a model lost the model filter (and the
named study); D2 case-insensitive model matching could join distinct source
models; D3 "net-zero study" was read as the Net Zero scenario; D4 the /query
source digest did not cover the scientific identity modules.

Fixture labels and modelIds are copied from the live cache
(cache/_6c67a8088e5e86bc.json); observation values are fixture values.
"""
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import model_aliases
from canonical_aliases import canonical_scenario_from_query, without_study_references
from canonical_identity import resolve_availability_models
from query_plan import build_query_plan

CATALOGUE = ['GCAM', 'GCAM-PR 5.3', 'GCAM-PR 7.0', 'GEMINI-E3', 'GEMINI-E3 7.0', 'ICES-XPS 1.0', 'ICES-XPS 1.1',
             'E3ME 6.1', 'E3ME-FTT', 'MUSE', 'ALADIN', 'FORECAST', 'TIAM_Grantham', 'TIAM_Grantham 3.2']


def setUpModule():
    global _SAVED
    _SAVED = (dict(model_aliases._CATALOGUE_FAMILY_DISPLAY), set(model_aliases._CATALOGUE_NUMERIC_NAMES))
    model_aliases.register_model_display_names(CATALOGUE)


def tearDownModule():
    model_aliases._CATALOGUE_FAMILY_DISPLAY.clear()
    model_aliases._CATALOGUE_FAMILY_DISPLAY.update(_SAVED[0])
    model_aliases._CATALOGUE_NUMERIC_NAMES.clear()
    model_aliases._CATALOGUE_NUMERIC_NAMES.update(_SAVED[1])


CO2 = 'Emissions|CO2'


def rec(ws, model, model_id, result_id, scenario, variable=CO2, region='World', unit='Mt CO2/yr', years=None):
    return {'workspace_code': ws, 'modelName': model, 'modelId': model_id, 'resultId': result_id,
            'scenario': scenario, 'variable': variable, 'region': region, 'unit': unit,
            'years': years if years is not None else {'2030': 1.0, '2050': 2.0}, 'study': 's'}


def fixture_records():
    return [
        rec('net-zero', 'GCAM', 96558, 1, 'Baseline', years={'2030': -100.0, '2050': 45595.44866}),
        rec('net-zero', 'GCAM', 96558, 2, 'CP_EI', years={'2030': 37516.0, '2050': 28519.0}),
        rec('world-headed', 'gcam', 42088, 3, 'Baseline', years={'2030': 42106.69, '2050': 45595.45}),
        rec('world-headed', 'gcam', 42088, 4, 'PR_Baseline'),
        rec('world-headed', 'e3me', 63136, 5, 'PR_Baseline'),
        rec('decipher', 'E3ME', 67280, 6, 'Baseline', variable='Biodiversity| Conservation Costs', unit='billion US$2017'),
        rec('world-headed', 'ices', 53244, 7, 'PR_Baseline', variable='Emissions|CO2|Energy'),
        rec('world-headed', 'ices', 53244, 8, 'PR_Baseline', variable='GDP|MER', region='IND', unit='billion US$2010/yr'),
        rec('net-zero', 'ICES-XPS 1.0', 93184, 9, 'NZE', variable='GDP|MER', region='IND', unit='billion US$2010/yr'),
        rec('eu-headed', 'ICES-XPS 1.1', 86978, 10, 'PR_WWH_CP', variable='GDP|MER', region='IND', unit='billion US$2010/yr'),
    ]


class PlannerTargets(unittest.TestCase):
    """D1: a model named as a filter is not a requested output list."""

    def targets(self, query):
        return build_query_plan(query, available_models=['GCAM', 'gcam', 'E3ME']).availability_targets

    def test_from_model_is_a_filter_not_a_target(self):
        self.assertEqual(self.targets('Which scenarios have Emissions|CO2 data for World from model GCAM?'),
                         ('scenario',))
        self.assertEqual(self.targets('In workspace world-headed, which scenarios have Emissions|CO2 data '
                                      'for World from model GCAM?'), ('scenario',))

    def test_requested_model_list_is_still_a_target(self):
        self.assertEqual(self.targets('Which models have Emissions|CO2 data for World?'), ('model',))
        self.assertEqual(self.targets('Which models report Emissions|CO2 for World?'), ('model',))

    def test_value_question_with_scenario_qualifier_is_not_availability(self):
        plan = build_query_plan('What is the interest rate for E3ME in Argentina in 2030 under scenario '
                                'Baseline_High_Adapt vs Baseline in decipher?', available_models=['E3ME'])
        self.assertNotEqual(plan.intent, 'availability')


class StudyVersusScenario(unittest.TestCase):
    """D3: an explicit study code is not a scenario reference."""

    def test_study_references_do_not_select_net_zero_scenario(self):
        for query in ('What were the CO2 emissions of GCAM for World in 2050 in the net-zero study?',
                      'Show Emissions|CO2 for GCAM in World in 2050 in study net-zero',
                      'In workspace net-zero, show Emissions|CO2 for GCAM'):
            self.assertIsNone(canonical_scenario_from_query(query), query)

    def test_scenario_references_still_select_net_zero(self):
        for query in ('Show CO2 emissions for World in 2050 under net zero scenarios',
                      'net-zero scenarios for EU in 2050', 'emissions under NZE'):
            self.assertEqual(canonical_scenario_from_query(query), 'Net Zero', query)

    def test_study_and_scenario_in_one_question_keep_both_roles(self):
        query = 'In the net-zero study, show emissions under net zero scenarios'
        self.assertEqual(canonical_scenario_from_query(query), 'Net Zero')
        self.assertNotIn('net-zero study', without_study_references(query))

    def test_masking_leaves_ordinary_text(self):
        self.assertEqual(without_study_references('emissions under net zero'), 'emissions under net zero')


class AvailabilityModelResolution(unittest.TestCase):
    """D2: exact raw name or unique case variant only; collisions ask."""

    COLLISIONS = [('GCAM', 'gcam'), ('E3ME', 'e3me'), ('MUSE', 'muse'), ('ALADIN', 'aladin'),
                  ('FORECAST', 'forecast'), ('GEMINI-E3', 'Gemini-E3')]

    def test_six_collisions_are_ambiguous_without_a_study(self):
        for upper, other in self.COLLISIONS:
            result = resolve_availability_models(upper, [upper, other], scoped=False)
            self.assertEqual(result['status'], 'ambiguous', upper)
            self.assertEqual(sorted(result['models']), sorted([upper, other]))

    def test_exact_lower_case_source_name_resolves_without_clarification(self):
        for upper, other in self.COLLISIONS:
            if other == other.lower():
                self.assertEqual(resolve_availability_models(other, [upper, other], scoped=False),
                                 {'status': 'exact', 'models': [other]}, other)

    def test_case_variant_within_one_scope_resolves_to_that_source_name_only(self):
        self.assertEqual(resolve_availability_models('GCAM', ['gcam', 'MUSE'], scoped=True),
                         {'status': 'case_variant', 'models': ['gcam']})

    def test_exact_name_in_one_study_is_used(self):
        self.assertEqual(resolve_availability_models('GCAM', ['GCAM', 'TIAM_Grantham'], scoped=True),
                         {'status': 'exact', 'models': ['GCAM']})

    def test_unknown_or_other_version_is_not_resolved(self):
        self.assertEqual(resolve_availability_models('GCAM-PR 7.0', ['GCAM-PR 5.3'], scoped=False)['status'],
                         'none')
        self.assertEqual(resolve_availability_models('ICES-XPS 1.1', ['ICES-XPS 1.0', 'ices'], scoped=False)['status'],
                         'none')
        self.assertEqual(resolve_availability_models('ices', ['ICES-XPS 1.0', 'ices'], scoped=False),
                         {'status': 'exact', 'models': ['ices']})


class ManagerAvailabilityRoute(unittest.TestCase):
    """D1-D3 through the legacy /query manager with the LLM disabled."""

    @classmethod
    def setUpClass(cls):
        from runtime_context import build_runtime_context
        cls._tmp = tempfile.TemporaryDirectory()
        cls.resources = build_runtime_context(
            models=[{'modelName': name} for name in CATALOGUE], ts=fixture_records(), vector_store=None,
            env={'OPENAI_API_KEY': 'test'}, metadata_cache_file=str(Path(cls._tmp.name) / 'metadata.pkl'),
        )
        model_aliases.register_model_display_names(CATALOGUE)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def ask(self, *queries):
        from manager import MultiAgentManager
        failing = MagicMock(side_effect=RuntimeError('LLM disabled'))
        self.resources['router_llm'] = failing
        with patch('manager.ChatOpenAI', return_value=failing), patch('query_extractor.ChatOpenAI', return_value=failing):
            manager = MultiAgentManager(self.resources, streaming=False)
            answers = [manager.route_query(query) for query in queries]
        return manager, answers

    def test_unscoped_gcam_asks_and_lists_both_source_ids(self):
        manager, (answer,) = self.ask('Which scenarios have Emissions|CO2 data for World from model GCAM?')
        self.assertIn('96558', answer)
        self.assertIn('42088', answer)
        self.assertNotIn('Scenarios (', answer)

    def test_named_study_bounds_rows_and_resolves_the_studys_source_model(self):
        _, (answer,) = self.ask('In workspace world-headed, which scenarios have Emissions|CO2 data for World '
                                'from model GCAM?')
        self.assertIn('Study: `world-headed`', answer)
        self.assertIn('Model: `gcam`', answer)
        self.assertIn('PR_Baseline', answer)
        self.assertNotIn('CP_EI', answer)  # net-zero GCAM only
        _, (answer,) = self.ask('In workspace net-zero, which scenarios have Emissions|CO2 data for World '
                                'from model GCAM?')
        self.assertIn('Model: `GCAM`', answer)
        self.assertIn('CP_EI', answer)
        self.assertNotIn('PR_Baseline', answer)

    def test_exact_raw_lower_case_name_is_used_without_clarification(self):
        _, (answer,) = self.ask('Which scenarios have Emissions|CO2 data for World from model gcam?')
        self.assertIn('Model: `gcam`', answer)
        self.assertNotIn('CP_EI', answer)

    def test_unique_case_variant_is_disclosed(self):
        # Within world-headed only `e3me` exists: the case variant is unique there.
        _, (answer,) = self.ask('In workspace world-headed, which scenarios have Emissions|CO2 data for World '
                                'from model E3ME?')
        self.assertIn('read as source model `e3me`', answer)

    def test_identity_uses_all_source_models_not_only_those_with_the_variable(self):
        # Review finding 1: decipher's E3ME (67280) reports no Emissions|CO2, but it
        # is still a source model named E3ME; unscoped, "E3ME" must not become e3me.
        _, (answer,) = self.ask('Which scenarios have Emissions|CO2 data for World from model E3ME?')
        self.assertIn('67280', answer)
        self.assertIn('63136', answer)
        self.assertNotIn('read as source model', answer)

    def test_named_model_without_the_variable_gives_no_data_not_all_models(self):
        _, (answer,) = self.ask('Which scenarios have Emissions|CO2 data for World from model ices?')
        self.assertIn('Model: `ices`', answer)
        self.assertIn('no other model was used', answer)
        self.assertNotIn('Baseline', answer)

    def test_family_name_is_not_mapped_to_a_version_or_to_ices(self):
        _, (answer,) = self.ask('Which scenarios have GDP|MER data for IND from model ICES-XPS?')
        self.assertIn('not an exact source model name', answer)
        self.assertNotIn('Scenarios (', answer)

    def test_elliptical_follow_up_to_unresolved_model_asks_again(self):
        # Review finding 3: the unresolved model filter must not silently disappear.
        _, (first, second) = self.ask('Which scenarios have GDP|MER data for IND from model ICES-XPS?',
                                      'And for Emissions|CO2?')
        self.assertIn('not an exact source model name', first)
        self.assertIn('named model `ICES-XPS`, which is not resolved yet', second)
        self.assertIn('ICES-XPS 1.1', second)
        self.assertNotIn('Scenarios (', second)
        self.assertNotIn('multiple', second)

    def test_new_question_or_named_model_after_unresolved_model_is_answered(self):
        _, (_, independent) = self.ask('Which scenarios have GDP|MER data for IND from model ICES-XPS?',
                                       'Which scenarios have Emissions|CO2 data for World from model gcam?')
        self.assertNotIn('not resolved yet', independent)
        self.assertIn('Model: `gcam`', independent)
        _, (_, named) = self.ask('Which scenarios have GDP|MER data for IND from model ICES-XPS?',
                                 'And for model ices?')
        self.assertNotIn('not resolved yet', named)

    def test_net_zero_study_is_a_study_and_follow_up_keeps_scope(self):
        manager, answers = self.ask('What were the CO2 emissions of GCAM for World in 2050 in the net-zero study?',
                                    'what about 2030?')
        body = answers[0].split('Relevant IAM PARIS links')[0]
        self.assertIn('45,595', body)
        self.assertNotIn('Net Zero', body)  # links may name studies about net zero
        self.assertIn('-100', answers[1])
        self.assertEqual(manager.last_entities.get('workspace_code'), 'net-zero')


class SourceDigestCoverage(unittest.TestCase):
    """D4: the /query digest covers the scientific modules; Discovery is unchanged."""

    def test_manifests(self):
        import runtime_build as rb
        self.assertEqual(rb.LEGACY_V1_FILES, (
            'fastapi_app.py', 'manager.py', 'data_utils.py', 'query_extractor.py', 'query_plan.py',
            'resolved_scope.py', 'canonical_aliases.py', 'model_aliases.py', 'contextual_variable.py',
            'contextual_year.py', 'contextual_dimensions.py', 'scientific_routing.py', 'scientific_integrity.py',
            'runtime_build.py', 'year_filters.py', 'main.py', 'record_cache.py'))
        for name in ('canonical_identity.py', 'record_labels.py', 'runtime_context.py', 'scientific_binding.py',
                     'scientific_calculation.py', 'scientific_intent.py', 'model_availability.py',
                     'natural_scientific.py', 'turn_intent.py', 'answer_fulfilment.py', 'exclusion_guard.py',
                     'config/model_identity_map.json'):
            self.assertIn(name, rb.FILES)
            self.assertNotIn(name, rb.LEGACY_V1_FILES)
        self.assertEqual(rb.source_fingerprint(Path(rb.__file__).parent)['manifest_version'], 7)
        self.assertTrue(rb.source_fingerprint(Path(rb.__file__).parent)['complete'])
        self.assertEqual(rb.discovery_source_fingerprint(Path(rb.__file__).parent)['manifest_version'], 2)

    def test_each_scientific_file_changes_the_query_digest_only(self):
        import runtime_build as rb
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in set(rb.FILES) | set(rb.DISCOVERY_FILES):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(name)
            query_before = rb.source_fingerprint(root)['source_digest']
            discovery_before = rb.discovery_source_fingerprint(root)['source_digest']
            self.assertIsNotNone(query_before)
            for name in rb.SCIENTIFIC_FILES:
                original = (root / name).read_text()
                (root / name).write_text(original + ' changed')
                if name not in rb.DISCOVERY_FILES:
                    self.assertEqual(rb.discovery_source_fingerprint(root)['source_digest'], discovery_before, name)
                self.assertNotEqual(rb.source_fingerprint(root)['source_digest'], query_before, name)
                (root / name).write_text(original)
            self.assertEqual(rb.source_fingerprint(root)['source_digest'], query_before)

    def test_digest_is_not_a_dataset_hash(self):
        import runtime_build as rb
        self.assertIn('not a dataset hash', rb.__doc__)
        self.assertEqual(len(hashlib.sha256().hexdigest()), 64)


class QualityGateCoverage(unittest.TestCase):
    """D5: every test module is gated, either hermetic or real-data."""

    def test_all_test_modules_are_in_a_gate_list(self):
        import quality_gate
        root = Path(quality_gate.__file__).parent
        gated = set(quality_gate.UNIT_TEST_MODULES) | set(quality_gate.REAL_DATA_TEST_MODULES)
        self.assertEqual(sorted(p.name for p in root.glob('test_*.py') if p.name not in gated), [])
        self.assertFalse(set(quality_gate.UNIT_TEST_MODULES) & set(quality_gate.REAL_DATA_TEST_MODULES))


if __name__ == '__main__':
    unittest.main()
