import math
import unittest
from temporal_discovery import (
    parse_temporal_request, catalogue_variable, hydrogen_production_variable,
    reported_values, trim_to_years, choose_discrete_slice,
)


def finite(v):
    try:
        return v is not None and not isinstance(v, bool) and math.isfinite(float(v))
    except (ValueError, TypeError, OverflowError):
        return False


def row(region='World', *, study='world-headed', variable='Emissions|CO2',
        model='GCAM', scenario='Baseline', unit='Mt CO2/yr', years=None):
    return dict(workspace_code=study, variable=variable, region=region, modelName=model,
                scenario=scenario, unit=unit, years=dict(years if years is not None else {'2030': 10, '2040': 999, '2050': 20}))


def same(a, b):
    return a.casefold() == b.casefold()


class Sprint2DSelectionTests(unittest.TestCase):
    def test_pilot_discrete_comparison(self):
        r = parse_temporal_request('In world-headed, compare CO2 emissions for India and China in 2030 and 2050; keep both regions.')
        self.assertEqual((r.kind, r.workspace, r.regions, r.years), ('discrete', 'world-headed', ('India', 'China'), (2030, 2050)))

    def test_three_years_and_dedup(self):
        r = parse_temporal_request('Show GDP|PPP for World in 2050, 2030, 2040 and 2030.')
        self.assertEqual(r.years, (2030, 2040, 2050))

    def test_ranges_are_not_discrete(self):
        for q in ['Show GDP|PPP for World from 2030 to 2050.', 'Show GDP|PPP for World between 2030 and 2050.', 'Show GDP|PPP for World in 2030-2050.', 'Show GDP|PPP for World in 2050.']:
            self.assertIsNone(parse_temporal_request(q))

    def test_unsupported_constraints_not_consumed(self):
        for q in ['Show GDP|PPP for World in 2030 and 2050 under Baseline.', 'Show GDP|PPP for World using GCAM in 2030 and 2050.', 'Which years have published GDP|PPP for World under Baseline?', 'List available variables related to hydrogen production in world-headed for India.']:
            self.assertIsNone(parse_temporal_request(q))

    def test_discovery_grammar(self):
        self.assertEqual(parse_temporal_request('Which years have published GDP|PPP for World?').kind, 'years')
        self.assertEqual(parse_temporal_request('List available variables related to hydrogen production in world-headed.').kind, 'topic')
        self.assertEqual(parse_temporal_request('Which studies have projections of solar capacity for India?').kind, 'studies')
        self.assertEqual(parse_temporal_request('Which years have published GDP|PPP for World in world-headed?').workspace, 'world-headed')

    def test_alias_exactness(self):
        self.assertEqual(catalogue_variable('solar capacity', ['Capacity|Electricity|Solar|PV']), '')
        self.assertEqual(catalogue_variable('solar capacity', ['Capacity|Electricity|Solar']), 'Capacity|Electricity|Solar')
        self.assertEqual(catalogue_variable('gdp|ppp', ['GDP|PPP', 'GDP|MER']), 'GDP|PPP')

    def test_topic_keeps_production_paths_only(self):
        for v in ['Secondary Energy|Hydrogen', 'Secondary Energy|Hydrogen|Biomass', 'Production|Hydrogen']:
            self.assertTrue(hydrogen_production_variable(v))
        for v in ['Agricultural Production', 'Price|Hydrogen', 'Capacity|Hydrogen', 'Final Energy|Hydrogen', 'Emissions|CO2|Hydrogen']:
            self.assertFalse(hydrogen_production_variable(v))

    def test_finite_values_and_no_mutation(self):
        original = row(years={'2030': 0, '2040': 999, '2050': None, '2060': float('nan'), '2070': False})
        original['2050'] = 7
        trimmed = trim_to_years(original, (2030, 2050), finite)
        self.assertEqual(trimmed['years'], {'2030': 0, '2050': 7})
        self.assertEqual(original['years']['2040'], 999)
        self.assertEqual(original['2050'], 7)
        self.assertNotIn('2050', trimmed)

    def test_discrete_slice_prefers_joint_coverage_not_volume(self):
        rows = [row('IND'), row('CHN'), *[row('IND', study='other-study', model=f'M{i}') for i in range(9)]]
        study, unit, selected, coverage = choose_discrete_slice(rows, ('IND', 'CHN'), (2030, 2050), finite, same)
        self.assertEqual(study, 'world-headed')
        self.assertEqual(len(selected), 2)
        self.assertEqual(len(coverage), 4)
        self.assertTrue(all('2040' not in r['years'] for r in selected))

    def test_missing_year_and_incompatible_unit_do_not_fill_gap(self):
        rows = [row('IND', years={'2030': 0, '2050': None}), row('CHN', unit='Gt CO2/yr', years={'2050': 1})]
        _, _, selected, coverage = choose_discrete_slice(rows, ('IND', 'CHN'), (2030, 2050), finite, same)
        self.assertEqual(len(selected), 1)
        self.assertEqual(len(coverage), 1)

    def test_conflicting_cells_reject_slice(self):
        a = row(years={'2030': 1}); b = row(years={'2030': 2})
        self.assertIsNone(choose_discrete_slice([a,b], ('World',), (2030, 2050), finite, same))
        a['2030'] = 3
        with self.assertRaises(ValueError):
            reported_values(a, finite)


class Sprint2DManagerTests(unittest.TestCase):
    def manager(self, records):
        from test_phase0_sprint2c import Sprint2CManagerTests
        mgr = Sprint2CManagerTests().manager(records)
        mgr.entity_extractor.available_regions = sorted({r['region'] for r in records})
        mgr.entity_extractor.available_variables = sorted({r['variable'] for r in records})
        mgr.entity_extractor.available_years = [2030, 2040, 2050]
        return mgr

    def test_discrete_region_comparison_preserves_exact_years(self):
        from resolved_scope import has_numeric_result_table
        mgr = self.manager([row('IND'), row('CHN'), row('World'), row('IND', study='other-study')])
        answer = mgr.route_query('In world-headed, compare CO2 emissions for India and China in 2030 and 2050; keep both regions.')
        self.assertTrue(has_numeric_result_table(answer), answer)
        self.assertNotIn('2040', answer)
        self.assertNotIn('999', answer)
        self.assertEqual(mgr.last_entities['requested_years'], [2030, 2050])
        self.assertEqual(set(mgr.last_entities['regions']), {'IND', 'CHN'})
        self.assertEqual(mgr.last_entities['workspace_code'], 'world-headed')
        self.assertEqual(mgr.last_route_decision['reason'], 'bounded temporal/discovery request')

    def test_available_years_projection_not_numeric_answer(self):
        from resolved_scope import has_numeric_result_table
        mgr = self.manager([row(variable='GDP|PPP', years={'2030': 0, '2040': None, '2050': 7}), row('EU', variable='GDP|PPP', years={'2040': 7}), row(variable='GDP|MER', years={'2040': 5})])
        answer = mgr.route_query('Which years have published GDP|PPP for World?')
        self.assertFalse(has_numeric_result_table(answer))
        self.assertEqual(mgr.response_entities()['available_years'], [2030, 2050])
        self.assertNotIn('2040', answer)

    def test_topic_and_study_projections(self):
        records = [row(variable='Secondary Energy|Hydrogen'), row(variable='Price|Hydrogen'), row(variable='Production|Hydrogen', study='other-study'), row('IND', variable='Capacity|Electricity|Solar'), row('IND', variable='Capacity|Electricity|Solar', study='other-study', years={'2050': None}), row('EU', variable='Capacity|Electricity|Solar', study='other-study')]
        mgr = self.manager(records)
        answer = mgr.route_query('List available variables related to hydrogen production in world-headed.')
        self.assertIn('Secondary Energy|Hydrogen', answer)
        self.assertNotIn('Price|Hydrogen', answer)
        self.assertNotIn('Production|Hydrogen', answer)
        self.assertEqual(mgr.response_entities()['workspace_code'], 'world-headed')
        mgr = self.manager(records)
        answer = mgr.route_query('Which studies have projections of solar capacity for India?')
        self.assertIn('world-headed', answer)
        self.assertNotIn('other-study', answer)
        self.assertEqual(mgr.response_entities()['available_studies'], ['world-headed'])

    def test_provenance_exact_year_membership(self):
        from fastapi_app import _count_matching_records, _build_data_provenance
        records = [row(years={'2030': 0}), row(years={'2040': 9}, scenario='Other'), row(years={'2050': 10}, scenario='Policy')]
        scope = {'workspace_code': 'world-headed', 'variable': 'Emissions|CO2', 'region': 'World', 'start_year': 2030, 'end_year': 2050, 'requested_years': [2030, 2050]}
        self.assertEqual(_count_matching_records({'ts': records}, scope), 2)
        provenance = _build_data_provenance({'ts': records}, scope, 'Discrete years 2030 and 2050.', {'agent': 'data_query', 'source': 'deterministic'})
        self.assertEqual(provenance['selected_filters']['requested_years'], [2030, 2050])
        self.assertEqual(provenance['selected_filters']['years'], '2030, 2050')
        self.assertEqual(provenance['matched_record_count'], 2)

    def test_provenance_discovery_excludes_non_finite(self):
        from fastapi_app import _count_matching_records
        records = [row(years={'2030': 0}), row(years={'2030': None}), row(years={'2030': float('inf')}), row(study='', years={'2030': 5})]
        self.assertEqual(_count_matching_records({'ts': records}, {'variable': 'Emissions|CO2', 'region': 'World', 'reported_only': True}), 1)


class Sprint2DPresentationTests(unittest.TestCase):
    def test_mixed_model_and_year_tables_preserve_years(self):
        from unittest.mock import patch
        from fastapi_app import _split_answer_payload
        text = (
            '| Model | Scenario | 2030 | 2050 | Unit |\n'
            '|---|---|---|---|---|\n'
            '| 987654 | Baseline | 5 | 7 | Mt CO2/yr |\n\n'
            '**GCAM - Baseline**\n'
            '| Year | Value | Unit |\n'
            '|---|---|---|\n'
            '| 2030 | 4,017 | Mt CO2/yr |\n'
            '| 2050 | 5,530 | Mt CO2/yr |\n'
        )
        with patch('fastapi_app.is_catalogue_numeric_name', return_value=False):
            answer, _, _, _ = _split_answer_payload(text)
        self.assertIn('| Unlabelled source model | Baseline | 5 | 7 |', answer)
        self.assertIn('| 2030 | 4,017 | Mt CO2/yr |', answer)
        self.assertIn('| 2050 | 5,530 | Mt CO2/yr |', answer)
        self.assertEqual(answer.count('Unlabelled source model'), 1)

    def test_model_table_state_resets_and_known_numeric_labels_survive(self):
        from unittest.mock import patch
        from fastapi_app import _sanitize_model_presentation_text
        text = (
            '| Model | Scenario | 2050 | Unit |\n'
            '|---|---|---|---|\n'
            '| 42 | Baseline | 7 | GW |\n'
            '| Year | Value | Unit |\n'
            '|---|---|---|\n'
            '| 2050 | 10 | GW |\n\n'
            '| Model | Scenario | 2050 | Unit |\n'
            '|---|---|---|---|\n'
            '| 987654 | Policy | 8 | GW |\n'
        )
        with patch('fastapi_app.is_catalogue_numeric_name', side_effect=lambda label: label == '42'):
            answer = _sanitize_model_presentation_text(text)
        self.assertIn('| 42 | Baseline | 7 | GW |', answer)
        self.assertIn('| 2050 | 10 | GW |', answer)
        self.assertIn('| Unlabelled source model | Policy | 8 | GW |', answer)
        self.assertEqual(answer.count('Unlabelled source model'), 1)
