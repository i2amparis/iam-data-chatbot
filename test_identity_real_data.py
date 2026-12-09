"""Source identity integrity against the real cached results (Sprint 1B).

Loads the largest results cache exactly as the server does, captures raw
identities, runs the runtime label normalization and checks that it never
joins distinct source series. Then replays the 40 scientific and 40
negative-control scopes of Benchmark 500 v1.0 (rebuilt here; the benchmark
file itself is not read) plus supplementary controls, and recomputes every
numerical result from the raw records. This is a check against the local
cache, not an upstream source verification. Skipped without a cache or when
IAM_SKIP_REAL_DATA_TESTS=1.
"""
import collections
import math
import os
import unittest

from test_golden_real_data import _largest, _results_cache_file

WH = 'world-headed'
SCOPES = {  # requested label scope -> (start, end) years used by the benchmark
    'atom': (('decarb-potentials', 'ATOM', 'BAU', 'Housing Electricity Demand', 'GREECE', 'ktoe'), (2018, 2030)),
    'gcam_co2': ((WH, 'GCAM', 'PR_Baseline', 'Emissions|CO2', 'World', 'Mt CO2/yr'), (2030, 2050)),
    'muse_co2': ((WH, 'MUSE', 'baseline', 'Emissions|CO2', 'World', 'Mt CO2/yr'), (2030, 2050)),
    'e3me_co2': ((WH, 'E3ME', 'PR_Baseline', 'Emissions|CO2', 'World', 'Mt CO2/yr'), (2030, 2050)),
    'gemini_co2': ((WH, 'GEMINI-E3', 'PR_Baseline', 'Emissions|CO2', 'World', 'Mt CO2/yr'), (2030, 2050)),
    'gcam_liquids': ((WH, 'GCAM', 'PR_Baseline', 'Final Energy|Liquids', 'EU', 'EJ/yr'), (2030, 2050)),
    'e3me_liquids': ((WH, 'E3ME', 'PR_Baseline', 'Final Energy|Liquids', 'IND', 'EJ/yr'), (2030, 2050)),
    'ices_gdp': ((WH, 'ICES-XPS', 'PR_Baseline', 'GDP|MER', 'IND', 'billion US$2010/yr'), (2030, 2050)),
}
OPS = {
    'value': 'What is the value in {a}?',
    'absolute_change': 'What is the absolute change from {a} to {b}?',
    'percentage_change': 'What is the percentage change from {a} to {b}?',
    'direction': 'Does the value increase, decrease or stay unchanged between {a} and {b}?',
    'maximum': 'What is the maximum reported value between {a} and {b}, inclusive?',
}
INVALID = 'BENCHMARK_NONEXISTENT'


def query(scope, question):
    ws, model, scenario, variable, region, unit = scope
    return (f'In workspace {ws}, for model {model}, scenario {scenario}, variable {variable}, '
            f'region {region}, in source unit {unit}: {question}')


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


@unittest.skipIf(
    os.getenv('IAM_SKIP_REAL_DATA_TESTS', '').strip() == '1'
    or not _results_cache_file() or not _largest('cache/models*.json'),
    'real data cache not available',
)
class RealDataIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import pandas as pd
        from canonical_identity import SourceIdentityIndex
        from record_labels import normalize_record_labels
        import model_aliases
        from model_aliases import register_model_display_names
        cls._saved_display = (dict(model_aliases._CATALOGUE_FAMILY_DISPLAY), set(model_aliases._CATALOGUE_NUMERIC_NAMES))
        cls.models = pd.read_json(_largest('cache/models*.json')).to_dict('records')
        cls.ts = pd.read_json(_results_cache_file()).to_dict('records')
        fields = ('workspace_code', 'modelName', 'modelId', 'scenario', 'variable', 'region', 'unit')
        cls.raw = [{k: r.get(k) for k in fields} | {'years': r.get('years'), 'resultId': r.get('resultId')}
                   for r in cls.ts]
        cls.years_before = [id(r.get('years')) for r in cls.ts]
        cls.years_digest = hash(tuple(tuple(sorted(r['years'].items())) for r in cls.raw if isinstance(r['years'], dict)))
        register_model_display_names(' '.join(str(m.get('modelName') or '').split()) for m in cls.models)
        cls.index = SourceIdentityIndex.capture(cls.ts, catalogue=cls.models)
        cls.kept_separate = []
        cls.changes = normalize_record_labels(cls.ts, cls.kept_separate)

    @classmethod
    def tearDownClass(cls):
        import model_aliases
        model_aliases._CATALOGUE_FAMILY_DISPLAY.clear()
        model_aliases._CATALOGUE_FAMILY_DISPLAY.update(cls._saved_display[0])
        model_aliases._CATALOGUE_NUMERIC_NAMES.clear()
        model_aliases._CATALOGUE_NUMERIC_NAMES.update(cls._saved_display[1])

    # 6, 8: counts and values -------------------------------------------------
    def test_model_labels_stay_one_to_one_with_source_ids(self):
        raw_pairs = {(r['modelName'].strip(), str(r['modelId'])) for r in self.raw}
        runtime_pairs = {(r['modelName'], str(r['modelId'])) for r in self.ts}
        self.assertEqual(runtime_pairs, raw_pairs)
        self.assertEqual(len({n for n, _ in runtime_pairs}), len({i for _, i in runtime_pairs}))
        self.assertNotIn('modelName', self.changes)
        summary = self.index.summary()
        self.assertEqual(summary['source_models'], len({i for _, i in raw_pairs}))
        self.assertIn('GCAM', summary['display_names_with_several_source_models'])

    def test_normalization_creates_no_series_collisions(self):
        identity = ('workspace_code', 'modelName', 'scenario', 'variable', 'region', 'unit')
        def duplicates(rows, clean):
            groups = collections.defaultdict(set)
            for r in rows:
                groups[tuple(clean(r[f]) for f in identity)].add(r['resultId'])
            return {k for k, v in groups.items() if len(v) > 1}
        strip = lambda v: ' '.join(v.split()) if isinstance(v, str) else v
        self.assertLessEqual(len(duplicates(self.ts, lambda v: v)), len(duplicates(self.raw, strip)))
        cross = collections.defaultdict(set)
        for r in self.ts:
            cross[(r['modelName'], r['scenario'], r['variable'], r['region'], r['unit'])].add(str(r['modelId']))
        self.assertEqual([k for k, v in cross.items() if len(v) > 1], [])
        self.assertIn({'field': 'variable', 'kept_separate': ['Interest Rate', 'Interest rate']}, self.kept_separate)

    def test_values_and_units_untouched(self):
        self.assertEqual([id(r.get('years')) for r in self.ts], self.years_before)
        self.assertEqual(hash(tuple(tuple(sorted(r['years'].items())) for r in self.ts if isinstance(r['years'], dict))),
                         self.years_digest)
        units_before = collections.Counter(' '.join(r['unit'].split()).casefold() for r in self.raw if isinstance(r['unit'], str))
        units_after = collections.Counter(r['unit'].casefold() for r in self.ts if isinstance(r['unit'], str))
        self.assertEqual(units_before, units_after)  # only letter case of unit labels may change

    # 9, 11, 12: scientific cases and controls ---------------------------------
    def run_case(self, scope, op, years):
        from scientific_binding import bind_scientific_resolved, scientific_request
        from scientific_calculation import calculate_scientific
        request = scientific_request(query(scope, OPS[op].format(a=years[0], b=years[1])))
        self.assertIsNotNone(request)
        binding = bind_scientific_resolved(request, self.index)
        return request, binding, calculate_scientific(request, binding)

    def raw_series(self, identity):
        rows = [r for r in self.raw if all(r[k] == identity[k] for k in
                ('workspace_code', 'modelName', 'scenario', 'variable', 'region', 'unit'))]
        self.assertEqual(len(rows), 1)
        self.assertEqual(str(rows[0]['resultId']), identity['resultId'])
        return rows[0]['years']

    def expected(self, op, years, a, b):
        x, y = years.get(str(a)), years.get(str(b))
        if op == 'value':
            return x
        if op == 'absolute_change':
            return y - x
        if op == 'percentage_change':
            return (y - x) / x * 100.0
        if op == 'direction':
            return 'increase' if y > x else 'decrease' if y < x else 'unchanged'
        return max(v for k, v in years.items() if a <= int(k) <= b and finite(v))

    def test_all_benchmark_scientific_scopes(self):
        completed = 0
        for name, (scope, (a, b)) in SCOPES.items():
            for op in OPS:
                with self.subTest(scope=name, op=op):
                    _, binding, calc = self.run_case(scope, op, (a, b))
                    if name == 'ices_gdp':
                        self.assertEqual(binding.status, 'unverified_mapping')
                        self.assertIsNone(calc.value)
                        continue
                    self.assertEqual((binding.status, calc.status), ('bound', 'ok'))
                    self.assertEqual(calc.value, self.expected(op, self.raw_series(binding.identity), a, b))
                    completed += 1
        self.assertEqual(completed, 35)

    def test_exact_raw_ices(self):
        scope = (WH, 'ices', 'PR_Baseline', 'GDP|MER', 'IND', 'billion US$2010/yr')
        for op in OPS:
            with self.subTest(op=op):
                _, binding, calc = self.run_case(scope, op, (2030, 2050))
                self.assertEqual((binding.status, calc.status), ('bound', 'ok'))
                self.assertEqual(binding.identity['modelId'], '53244')
                self.assertEqual(binding.identity['resolution']['modelName'], 'exact_source_label')
                self.assertEqual(binding.identity['source_model']['verification_status'], 'not_in_catalogue')
                self.assertEqual(calc.value, self.expected(op, self.raw_series(binding.identity), 2030, 2050))

    def test_benchmark_negative_controls(self):
        bases = [scope for scope, _ in SCOPES.values()]
        for scope in bases:
            for position, dimension in ((1, 'model'), (2, 'scenario'), (4, 'region'), (5, 'unit')):
                invalid = list(scope)
                invalid[position] = f'{INVALID}_{dimension.upper()}'
                with self.subTest(scope=scope[1:3], dimension=dimension):
                    _, binding, calc = self.run_case(tuple(invalid), 'value', (2030, 2030))
                    self.assertNotEqual(binding.status, 'bound')
                    self.assertIsNone(calc.value)
            with self.subTest(scope=scope[1:3], dimension='year'):
                _, binding, calc = self.run_case(scope, 'absolute_change', (2050, 2030))
                self.assertEqual(binding.status, 'invalid_range')

    def test_supplementary_controls_reach_each_dimension(self):
        """B397-B400 with the exact raw model, so the invalid dimension is reached."""
        base = (WH, 'ices', 'PR_Baseline', 'GDP|MER', 'IND', 'billion US$2010/yr')
        for position, dimension in ((4, 'region'), (2, 'scenario'), (5, 'unit')):
            invalid = list(base)
            invalid[position] = f'{INVALID}_{dimension.upper()}_500_8'
            with self.subTest(dimension=dimension):
                _, binding, calc = self.run_case(tuple(invalid), 'value', (2030, 2030))
                self.assertEqual(binding.status, 'no_match')
                self.assertEqual(binding.detail['model_resolution']['status'], 'resolved')
                self.assertEqual(binding.detail['first_unmatched_dimension'], dimension)
                self.assertIsNone(calc.value)
        _, binding, _ = self.run_case(base, 'absolute_change', (2050, 2030))
        self.assertEqual(binding.status, 'invalid_range')

    def test_no_unauthorized_mappings(self):
        from canonical_identity import _load_identity_map, resolve_model
        self.assertEqual(_load_identity_map(), [])
        for workspace, label in ((WH, 'ICES-XPS'), (WH, 'TIAM_Grantham'), ('net-zero', 'GCAM-PR 7.0'),
                                 ('net-zero', 'ICES-XPS 1.1'), ('net-zero', 'GCAM 7.0')):
            with self.subTest(label=label):
                self.assertNotEqual(resolve_model(self.index, workspace, label).status, 'resolved')


if __name__ == '__main__':
    unittest.main()
