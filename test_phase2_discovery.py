import copy
import json
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from discovery_v1 import Snapshot, DiscoveryError, capabilities, validator, ERRORS
from discovery_http import register_discovery_routes

CONTRACT = Path(__file__).resolve().parent / 'docs/integration/discovery-v1'
sys.path.insert(0, str(CONTRACT))
from verify_contract import validate_exchange, validate  # canonical Phase 1 verifier

DIGEST = 'a'*64
STAMP = '2026-12-02T13:59:24.744728+00:00'
RID = '00000000-0000-4000-8000-000000000001'
V = 'Capacity|Electricity|Wind'

def row(model='gcam', *, variable=V, region='EU', study='world-headed', scenario='PR_Baseline', unit='GW', years=None):
    return {'workspace_code':study,'variable':variable,'region':region,'modelName':model,
            'scenario':scenario,'unit':unit,'years':{'2030':0,'2050':20} if years is None else years}


def req(target='modelName', **updates):
    filters = {'workspace_code':['world-headed'],'variable':[V],'region':['EU'], 'scenario':['PR_Baseline'],'unit':['GW']}
    filters.pop(target,None)
    if target == 'year':
        years = {'mode':'all'}
    else:
        years = {'mode':'discrete','values':[2030,2050]}
    return {'schema_version':'1.0','request_id':RID,'target':target,'filters':filters,'years':years,**updates}


def execute(rows, request=None):
    q = req() if request is None else request
    ans = Snapshot.capture(rows, STAMP).discover(q,DIGEST,time.monotonic()+10, lambda v: 'GCAM' if v=='gcam' else v)
    validate_exchange(q,ans)
    return ans


def counts(answer):
    return {option['value']:option['series_count'] for option in answer['options']}


class ServiceTests(unittest.TestCase):
    def error(self, code, rows, request=None):
        with self.assertRaises(DiscoveryError) as exc:
            execute(rows, request)
        self.assertEqual(exc.exception.code,code)

    def test_raw_model_and_label(self):
        a=execute([row(),row('tiam')]);self.assertEqual(counts(a),{'gcam':1,'tiam':1});self.assertEqual(a['options'][0]['label'],'GCAM')

    def test_exact_case_region_study_unit_scenario_variable(self):
        rows=[row(),row('A',region='eu'),row('B',study='eu-headed'),row('C',unit='gw'),row('D',scenario='pr_baseline'),row('E',variable=V.lower())]
        self.assertEqual(counts(execute(rows)),{'gcam':1})

    def test_raw_case_variants_not_collapsed(self):
        self.assertEqual(counts(execute([row(),row('GCAM')])),{'GCAM':1,'gcam':1})

    def test_preserve_raw_before_legacy_normalization(self):
        records=[row()];snap=Snapshot.capture(records,STAMP);records[0]['modelName']='GCAM';records[0]['region']='eu'
        self.assertEqual(counts(snap.discover(req(),DIGEST,time.monotonic()+5)),{'gcam':1})

    def test_zero_and_nonfinite(self):
        rows=[row('zero',years={'2030':0}),row('nan',years={'2030':float('nan')}),row('inf',years={'2050':float('inf')}),row('null',years={'2030':None}),row('bool',years={'2030':True}),row('text',years={'2030':'missing'})]
        self.assertEqual(counts(execute(rows)),{'zero':1})

    def test_missing_identity_observable(self):
        records=[row(),row(None),row(''),row('x ',unit='GW'),row('x',unit=None),row(42)]
        snap=Snapshot.capture(records,STAMP);self.assertEqual(snap.excluded_rows,5);self.assertEqual(snap.source_rows,6)
        self.assertEqual(counts(snap.discover(req(),DIGEST,time.monotonic()+5)),{'gcam':1})

    def test_duplicate_identical_collapses(self):
        self.assertEqual(counts(execute([row(),row(),row(years={'2040':1})])),{'gcam':1})

    def test_duplicate_disjoint_years(self):
        a=execute([row(years={'2030':1}),row(years={'2050':2})],req('year'));self.assertEqual(counts(a),{'2030':1,'2050':1});self.assertEqual(a['provenance']['matched_series_count'],1)

    def test_conflict(self):
        self.error('SOURCE_CONFLICT',[row(),row(years={'2030':1})])

    def test_conflict_outside_years_ignored(self):
        self.assertEqual(counts(execute([row(),row(years={'2040':1}),row(years={'2040':2})])),{'gcam':1})

    def test_nested_flat_conflict(self):
        r=row();r['2030']=5;self.error('SOURCE_CONFLICT',[r])

    def test_nested_flat_duplicate(self):
        r=row();r['2030']=0;self.assertEqual(counts(execute([r])),{'gcam':1})

    def test_flat_and_numeric_strings(self):
        r=row(years={});r['2030']='0';self.assertEqual(counts(execute([r])),{'gcam':1})

    def test_discrete_no_range_expansion(self):
        self.assertEqual(counts(execute([row(years={'2040':1})])),{})

    def test_inclusive_range(self):
        a=execute([row(years={'2040':1})],req(years={'mode':'range','start':2030,'end':2050}));self.assertEqual(counts(a),{'gcam':1})

    def test_year_overlap(self):
        a=execute([row(),row('tiam',years={'2030':1,'2040':2})],req('year'));self.assertEqual(counts(a),{'2030':2,'2040':1,'2050':1});self.assertEqual(a['provenance']['matched_series_count'],2)

    def test_or_within_and_across(self):
        q=req();q['filters']['region']=['EU','India'];self.assertEqual(counts(execute([row(),row(region='India'),row(region='World'),row(region='India',unit='MW')],q)),{'gcam':2})

    def test_workspace_projection(self):
        self.assertEqual(counts(execute([row(),row(study='eu-headed')],req('workspace_code'))),{'eu-headed':1,'world-headed':1})

    def test_variable_projection(self):
        self.assertEqual(counts(execute([row(),row(variable='GDP|PPP')],req('variable'))),{V:1,'GDP|PPP':1})

    def test_region_projection(self):
        self.assertEqual(counts(execute([row(),row(region='India')],req('region'))),{'EU':1,'India':1})

    def test_scenario_projection(self):
        self.assertEqual(counts(execute([row(),row(scenario='NDC')],req('scenario'))),{'NDC':1,'PR_Baseline':1})

    def test_unknown_exact_returns_no_data(self):
        q=req();q['filters']['region']=['eu'];a=execute([row()],q);self.assertEqual(a['status'],'no_data');self.assertEqual(a['provenance']['matched_series_count'],0)

    def test_option_limit(self):
        self.error('SCOPE_TOO_BROAD',[row(str(i)) for i in range(501)])

    def test_exactly_500_options(self):
        self.assertEqual(len(execute([row(str(i)) for i in range(500)])['options']),500)

    def test_snapshot_pin(self):
        s=Snapshot.capture([row()],STAMP);q=req(snapshot_id=s.snapshot_id);self.assertEqual(s.discover(q,DIGEST,time.monotonic()+5)['provenance']['snapshot_id'],s.snapshot_id)
        with self.assertRaises(DiscoveryError) as e: Snapshot.capture([row()],STAMP).discover(q,DIGEST,time.monotonic()+5)
        self.assertEqual(e.exception.code,'SNAPSHOT_CHANGED')

    def test_deadline(self):
        with self.assertRaises(DiscoveryError) as e: Snapshot.capture([row()],STAMP).discover(req(),DIGEST,time.monotonic()-1)
        self.assertEqual(e.exception.code,'DEADLINE_EXCEEDED')

    def test_invalid_requests(self):
        for q in [req(session_id='not-allowed'),req(years={'mode':'discrete','values':[2050,2030]}),req(years={'mode':'range','start':2050,'end':2030}),req(filters={'variable':[V],'region':['EU']}),req(request_id=RID+'\n')]:
            self.error('INVALID_REQUEST',[row()],q)

    def test_immutable_observations(self):
        rows=[row(),row('other')];before=copy.deepcopy(rows);execute(rows);self.assertEqual(rows,before)


class HttpTests(unittest.TestCase):
    def setUp(self):
        self.secret='test-key';self.snapshot=Snapshot.capture([row(),row('tiam')],STAMP);self.build={'complete':True,'source_digest':DIGEST};self.limited=False
        app=FastAPI()
        @app.get('/legacy')
        def legacy():return {'untouched':True}
        def rate(_):
            if self.limited:raise HTTPException(429)
        self.executor=register_discovery_routes(app,key=lambda:self.secret,snapshot=lambda:self.snapshot,build=lambda:self.build,rate_limit=rate,timeout=0.2)
        self.client=TestClient(app);self.header={'X-API-Key':'test-key'}

    def tearDown(self):
        self.client.close();self.executor.shutdown(wait=True,cancel_futures=True)

    def post(self,q=None,**kwargs):
        return self.client.post('/api/v1/discovery',json=req() if q is None else q,headers=kwargs.get('headers',self.header))

    def assert_error(self,res,code):
        self.assertEqual(res.status_code,ERRORS[code][0]);validate('error',res.json());self.assertEqual(res.json()['code'],code)

    def test_success_and_contract(self):
        response=self.post();self.assertEqual(response.status_code,200);validate_exchange(req(),response.json());self.assertEqual(counts(response.json()),{'gcam':1,'tiam':1})

    def test_capabilities(self):
        r=self.client.get('/api/v1/capabilities',headers=self.header);self.assertEqual(r.status_code,200);validate('capabilities',r.json())

    def test_missing_wrong_key(self):
        for headers in ({},{'X-API-Key':'wrong'}):self.assert_error(self.post(headers=headers),'UNAUTHENTICATED')
        self.assert_error(self.client.get('/api/v1/capabilities'),'UNAUTHENTICATED')

    def test_key_unset_fails_closed(self):
        self.secret='';self.assert_error(self.post(),'NOT_READY');self.assertEqual(self.client.get('/legacy').json(),{'untouched':True})

    def test_no_snapshot(self):
        self.snapshot=None;self.assert_error(self.post(),'NOT_READY')

    def test_manifest_incomplete(self):
        self.build={'complete':False,'source_digest':None};self.assert_error(self.post(),'NOT_READY')

    def test_rate_limit(self):
        self.limited=True;self.assert_error(self.post(),'RATE_LIMITED')

    def test_invalid_shape(self):
        self.assert_error(self.post(req(session_id='x')),'INVALID_REQUEST')

    def test_invalid_json_and_media_type(self):
        for content,media in [(b'{','application/json'),(b'{}','text/plain'),(b'{"a":1,"a":2}','application/json'),(b'{"x":NaN}','application/json')]:
            self.assert_error(self.client.post('/api/v1/discovery',content=content,headers={**self.header,'Content-Type':media}),'INVALID_REQUEST')

    def test_body_limit(self):
        self.assert_error(self.client.post('/api/v1/discovery',content=b' '*33000,headers={**self.header,'Content-Type':'application/json'}),'INVALID_REQUEST')

    def test_snapshot_mismatch(self):
        self.assert_error(self.post(req(snapshot_id='00000000-0000-4000-8000-000000000002')),'SNAPSHOT_CHANGED')

    def test_source_conflict_http(self):
        self.snapshot=Snapshot.capture([row(),row(years={'2030':4})],STAMP);self.assert_error(self.post(),'SOURCE_CONFLICT')

    def test_deadline_http(self):
        original=Snapshot.discover
        def slow(s,*a,**kw):time.sleep(.35);return original(s,*a,**kw)
        with patch.object(Snapshot,'discover',slow):self.assert_error(self.post(),'DEADLINE_EXCEEDED')

    def test_no_data_http(self):
        q=req();q['filters']['region']=['unknown'];r=self.post(q);self.assertEqual(r.status_code,200);validate_exchange(q,r.json());self.assertEqual(r.json()['status'],'no_data')

    def test_source_digest_returned(self):
        self.assertEqual(self.post().json()['provenance']['source_digest'],DIGEST)

if __name__=='__main__':unittest.main(verbosity=2)
