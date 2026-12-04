import math
import sys
import unittest
from scientific_binding import Binding, scientific_request, bind_scientific
from scientific_calculation import calculate_scientific, calculation_message
from test_scientific_binding import PREFIX

QUESTIONS = {
    'value': 'What is the value in 2005?',
    'absolute_change': 'What is the absolute change from 2005 to 2050?',
    'percentage_change': 'What is the percentage change from 2005 to 2050?',
    'direction': 'Does the value increase, decrease or stay unchanged between 2005 and 2050?',
    'maximum': 'What is the maximum reported value between 2005 and 2050, inclusive?',
}

def run(op, values):
    req = scientific_request(PREFIX + QUESTIONS[op])
    binding = bind_scientific(req, [{**req.scope, 'years': values}], scoped_response=True)
    return req, binding, calculate_scientific(req, binding)


class ScientificCalculationTests(unittest.TestCase):
    def test_point_zero(self):
        self.assertEqual(run('value', {'2005': 0})[2].value, 0)
    def test_point_negative(self):
        self.assertEqual(run('value', {'2005': -3.2})[2].value, -3.2)
    def test_signed_delta(self):
        self.assertEqual(run('absolute_change', {'2005': 10, '2050': 6})[2].value, -4)
    def test_percentage(self):
        self.assertEqual(run('percentage_change', {'2005': 10, '2050': 15})[2].value, 50)
    def test_negative_baseline(self):
        req, b, r = run('percentage_change', {'2005': -10, '2050': -5})
        self.assertEqual(r.value, -50)
        self.assertIn('baseline is negative', calculation_message(req,b,r))
    def test_zero_baseline(self):
        for v in [0, -0.0]:
            self.assertEqual(run('percentage_change', {'2005': v, '2050': 1})[2].status, 'zero_baseline')
    def test_all_directions(self):
        for v, label in [(1,'increase'),(-1,'decrease'),(0,'unchanged')]:
            self.assertEqual(run('direction', {'2005': 0, '2050': v})[2].value, label)
    def test_direction_no_subtraction_overflow(self):
        self.assertEqual(run('direction', {'2005': -1e308, '2050': 1e308})[2].value, 'increase')
    def test_negative_maximum_ties_and_window(self):
        req,b,r=run('maximum', {'2000':100,'2050':-2,'2020':-2,'2005':-3,'2010':None,'2015':float('nan'),'2025':True,'2030':'5','2100':100})
        self.assertEqual((r.value,r.years,len(r.observations)),(-2,(2020,2050),3))
        self.assertIn('year(s): 2020, 2050',calculation_message(req,b,r))
    def test_maximum_no_observations(self):
        self.assertEqual(run('maximum', {'2000':1,'2020':None})[2].status,'missing_year')
    def test_missing_endpoint(self):
        self.assertEqual(run('absolute_change', {'2005':1,'2050':None})[2].status,'missing_year')
    def test_overflow_delta(self):
        self.assertEqual(run('absolute_change', {'2005':-1e308,'2050':1e308})[2].status,'numeric_overflow')
    def test_overflow_percentage(self):
        self.assertEqual(run('percentage_change', {'2005':1e-300,'2050':1e300})[2].status,'numeric_overflow')
    def test_subnormal_percentage(self):
        req,b,r=run('percentage_change', {'2005':1e308,'2050':1e308})
        self.assertEqual((r.status,r.value),('ok',0))
    def test_bound_row_defensive_validation(self):
        req,b,r=run('value',{'2005':2})
        self.assertEqual(calculate_scientific(req,Binding('bound')).status,'invalid_binding')
        self.assertEqual(calculate_scientific(req,Binding('bound',{**b.row,'region':'other'})).status,'source_scope_mismatch')
        self.assertEqual(calculate_scientific(req,Binding('ambiguous')).status,'ambiguous')
    def test_finite_max_binary64_render(self):
        req,b,r=run('value',{'2005':sys.float_info.max})
        self.assertTrue(math.isfinite(r.value))
        self.assertIn(repr(sys.float_info.max),calculation_message(req,b,r))
    def test_same_year(self):
        req=scientific_request(PREFIX+QUESTIONS['absolute_change'].replace('2050','2005'))
        b=bind_scientific(req,[{**req.scope,'years':{'2005':7}}])
        r=calculate_scientific(req,b)
        self.assertEqual((r.value,len(r.observations)),(0,1))
    def test_scope_and_caveat(self):
        req,b,r=run('value',{'2005':4})
        text=calculation_message(req,b,r)
        for key,v in req.scope.items(): self.assertIn(f'{key}={v}',text)
        self.assertIn('not independently verified',text)
    def test_error_no_answer(self):
        req,b,r=run('percentage_change',{'2005':0,'2050':2})
        self.assertIn('No calculation was performed',calculation_message(req,b,r))
        self.assertIsNone(r.value)

if __name__=='__main__': unittest.main()
