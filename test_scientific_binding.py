import unittest
from scientific_binding import scientific_request, bind_scientific

PREFIX = "In workspace afolu, For model GCAM-PR 7.0, scenario Cons_All, variable 'Economy|A & B, region Africa_Eastern, in source unit EJ/y: "
Q = PREFIX + 'What is the absolute change from 2005 to 2050?'
REQ = scientific_request(Q)
ROW = {**REQ.scope, 'years': {'2005': 0, '2050': -2, '2100': 3}}

class ScientificBindingTests(unittest.TestCase):
    def test_exact_literal(self):
        self.assertEqual(REQ.scope['variable'], "'Economy|A & B")
        self.assertEqual(REQ.scope['unit'], 'EJ/y')
        self.assertEqual(bind_scientific(REQ,[ROW]).status,'bound')
    def test_every_dimension_mismatch(self):
        for k in REQ.scope:
            with self.subTest(field=k):
                self.assertEqual(bind_scientific(REQ,[{**ROW,k:'other'}]).status,'no_match')
    def test_alias_and_case_not_accepted(self):
        for k,v in [('unit','EJ/yr'),('region','africa_eastern'),('modelName','GCAM')]:
            self.assertEqual(bind_scientific(REQ,[{**ROW,k:v}]).status,'no_match')
    def test_duplicate_rejected(self):
        self.assertEqual(bind_scientific(REQ,[ROW,ROW]).status,'ambiguous')
    def test_other_units_do_not_hide_exact_match(self):
        self.assertEqual(bind_scientific(REQ,[{**ROW,'unit':'EJ/yr'},ROW],scoped_response=True).status,'bound')
    def test_scoped_response_mismatch(self):
        self.assertEqual(bind_scientific(REQ,[ROW,{**ROW,'workspace_code':'other'}],scoped_response=True).status,'source_scope_mismatch')
    def test_missing_workspace(self):
        row=dict(ROW); del row['workspace_code']
        self.assertEqual(bind_scientific(REQ,[row],scoped_response=True).status,'source_scope_mismatch')
    def test_year_missing_or_invalid(self):
        for v in [None,True,float('nan'),float('inf'),'4']:
            self.assertEqual(bind_scientific(REQ,[{**ROW,'years':{'2005':v,'2050':2}}]).status,'missing_year')
    def test_maximum_interval(self):
        req=scientific_request(PREFIX+'What is the maximum reported value between 2005 and 2050, inclusive?')
        self.assertEqual(bind_scientific(req,[{**ROW,'years':{'2020':-3}}]).status,'bound')
        self.assertEqual(bind_scientific(req,[{**ROW,'years':{'2100':3}}]).status,'missing_year')
    def test_invalid_range(self):
        req=scientific_request(Q.replace('2005 to 2050','2050 to 2005'))
        self.assertEqual(bind_scientific(req,[ROW]).status,'invalid_range')
    def test_unavailable_or_capped(self):
        self.assertEqual(bind_scientific(REQ,None).status,'source_unavailable')
        self.assertEqual(bind_scientific(REQ,[ROW]*1000,scoped_response=True).status,'source_limit')
    def test_no_flattened_year_fallback(self):
        self.assertEqual(bind_scientific(REQ,[{**REQ.scope,'2005':1,'2050':2}]).status,'invalid_year_map')
    def test_no_empty_scope(self):
        self.assertIsNone(scientific_request(Q.replace('Cons_All',' ')))
    def test_non_scientific_not_bound(self):
        self.assertIsNone(scientific_request(PREFIX+'Which years are available?'))

if __name__=='__main__': unittest.main()
