"""Local live audit: compare structured API discovery counts with the original cache.

Read-only. No LLM queries, no sessions, no retries. An unverifiable cache fails the
check rather than passing on fixture values or a different snapshot.
"""
import argparse
from collections import defaultdict, Counter
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import json
import math
import os
from pathlib import Path
import sys
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'docs/integration/discovery-v1'))
from verify_contract import validate_exchange, validate
from runtime_build import discovery_source_fingerprint

FIELDS=('workspace_code','variable','region','modelName','scenario','unit')
VARIABLE='Capacity|Electricity|Wind'
BASE={'workspace_code':['world-headed'],'variable':[VARIABLE],'region':['EU'],'scenario':['PR_Baseline'],'unit':['GW']}


def call(url,key,path,payload=None):
    start=time.monotonic()
    headers={'Accept':'application/json'}
    if key is not None:headers['X-API-Key']=key
    data=None
    if payload is not None:
        data=json.dumps(payload,allow_nan=False).encode();headers['Content-Type']='application/json'
    request=Request(url.rstrip('/')+path,headers=headers,data=data)
    try:
        with urlopen(request,timeout=45) as r:status=r.status;body=r.read(2*1024*1024+1)
    except HTTPError as e:status=e.code;body=e.read(2*1024*1024+1)
    if len(body)>2*1024*1024:raise ValueError('Response too large')
    return status,json.loads(body),round((time.monotonic()-start)*1000,2)


def make_request(target='modelName',*,years=None,filters=None,snapshot=None):
    f={k:list(v) for k,v in (BASE if filters is None else filters).items() if k!=target}
    q={'schema_version':'1.0','request_id':str(uuid4()),'target':target,'filters':f,
       'years':years or ({'mode':'all'} if target=='year' else {'mode':'discrete','values':[2030,2050]})}
    if snapshot:q['snapshot_id']=snapshot
    return q


def cache_path(root,stamp,explicit=None):
    if not stamp:raise ValueError('No attributable cache timestamp; audit cannot prove same source')
    expected=datetime.fromisoformat(stamp.replace('Z','+00:00')).timestamp()
    paths=[explicit] if explicit else sorted((root/'cache').glob('results*.json'))
    matches=[p for p in paths if p.is_file() and abs(p.stat().st_mtime-expected)<0.000002]
    if len(matches)!=1:raise ValueError(f'Expected exactly one cache file matching timestamp; found {len(matches)}')
    return matches[0]


def raw_counts(frame,q):
    """Independent dataframe-filtered oracle; no imports from discovery service."""
    for key,allowed in q['filters'].items():
        if key not in frame.columns:raise ValueError('Cache missing required filter field '+key)
        frame=frame.loc[frame[key].isin(allowed)]
    series=defaultdict(dict)
    for r in frame.to_dict('records'):
        identity=tuple(r.get(k) for k in FIELDS)
        # Exact wire-representable source identifiers; never trim/casefold.
        if not all(isinstance(v,str) and 0<len(v)<=300 and v==v.strip() and '\n' not in v and '\r' not in v for v in identity):continue
        fields=list(r.items())
        if isinstance(r.get('years'),dict):fields+=list(r['years'].items())
        for k,v in fields:
            y=str(k)
            if not (len(y)==4 and y.isascii() and y.isdigit() and 1900<=int(y)<=2999):continue
            selection=q['years']
            if selection['mode']=='discrete' and int(y) not in selection['values']:continue
            if selection['mode']=='range' and not selection['start']<=int(y)<=selection['end']:continue
            if v is None or isinstance(v,bool):continue
            try:
                if not math.isfinite(float(v)):continue
                number=Decimal(str(v))
            except (TypeError,ValueError,OverflowError,InvalidOperation):continue
            if y in series[identity] and series[identity][y]!=number:raise ValueError('Conflicting selected raw cache observations')
            series[identity][y]=number
    counts=Counter()
    for identity,values in series.items():
        if q['target']=='year':counts.update(values.keys())
        else:counts[identity[FIELDS.index(q['target'])]]+=1
    return dict(counts),len(series)


def run(args):
    key=os.environ.get('IAM_DISCOVERY_API_KEY','')
    if not key:raise ValueError('Set IAM_DISCOVERY_API_KEY in this terminal')
    report={'complete':False,'checks':{},'queries':[],'errors':[]}
    try:
        status,cap,ms=call(args.url,key,'/api/v1/capabilities');validate('capabilities',cap)
        report['capabilities']=cap;report['checks']['capabilities']=status==200
        local=discovery_source_fingerprint(ROOT);report['local_build']=local
        report['checks']['source_manifest']=local['complete'] and local['source_digest']==cap['source_digest']
        if not all(report['checks'].values()):raise ValueError('Capabilities or source fingerprint failed')
        first=make_request();status,ans,ms=call(args.url,key,'/api/v1/discovery',first)
        if status!=200:raise ValueError('Initial discovery returned '+str(status)+' '+str(ans.get('code')))
        validate_exchange(first,ans)
        snap=ans['provenance']['snapshot_id'];stamp=ans['provenance']['cache_timestamp']
        report['snapshot_id']=snap;report['cache_timestamp']=stamp
        path=cache_path(ROOT,stamp,args.cache);report['cache_file']=path.name
        # Same pandas cache reader semantics as runtime; raw labels have not been
        # through record_labels.normalize_record_labels. No use of rendered answers.
        import pandas as pd
        frame=pd.read_json(path)
        report['cache_rows']=len(frame)
        if not set(FIELDS).issubset(frame.columns):raise ValueError('Cache missing required identity field(s)')
        report['cache_excluded_invalid_identity_rows']=sum(
            not all(isinstance(v,str) and 0<len(v)<=300 and v==v.strip() and '\n' not in v and '\r' not in v for v in identity)
            for identity in frame[list(FIELDS)].itertuples(index=False,name=None)
        )
        def compare(q,status,res,latency):
            item={'request':q,'http_status':status,'latency_ms':latency,'response':res,'passed':False}
            try:
                if status!=200:raise ValueError('Unexpected HTTP status')
                validate_exchange(q,res)
                expected,total=raw_counts(frame,q)
                actual={o['value']:o['series_count'] for o in res['options']}
                item['expected_counts']=expected;item['expected_total']=total
                item['checks']={'counts':actual==expected,'total':res['provenance']['matched_series_count']==total,
                    'snapshot':res['provenance']['snapshot_id']==snap,'timestamp':res['provenance']['cache_timestamp']==stamp,
                    'digest':res['provenance']['source_digest']==local['source_digest']}
                item['passed']=all(item['checks'].values())
            except Exception as e:item['error']=str(e)
            report['queries'].append(item)
        compare(first,status,ans,ms)
        probes=[make_request(t,snapshot=snap) for t in ('workspace_code','region','scenario','year')]
        # A variable projection may return >500 options on an unconstrained
        # scope: narrow using the verified raw gcam identifier, one scenario/year.
        probes.append(make_request('variable',filters={**BASE,'modelName':['gcam']},years={'mode':'discrete','values':[2030]},snapshot=snap))
        probes.append(make_request(filters={**BASE,'variable':['Capacity|Electricity|Solar|PV']},snapshot=snap))
        probes.append(make_request(filters={**BASE,'region':['__missing_region__']},snapshot=snap))
        probes.append(make_request(years={'mode':'discrete','values':[2600]},snapshot=snap))
        probes.append(make_request(years={'mode':'range','start':2030,'end':2050},snapshot=snap))
        for q in probes:
            status,res,ms=call(args.url,key,'/api/v1/discovery',q);compare(q,status,res,ms)
        def error_probe(name,secret,q,code,expected_status):
            status,res,ms=call(args.url,secret,'/api/v1/discovery',q);valid=False
            try:validate('error',res);valid=True
            except Exception:pass
            passed=valid and status==expected_status and res.get('code')==code
            report['errors'].append({'name':name,'status':status,'response':res,'latency_ms':ms,'passed':passed})
        error_probe('missing_key',None,first,'UNAUTHENTICATED',401)
        error_probe('wrong_key',str(uuid4()),first,'UNAUTHENTICATED',401)
        error_probe('stale_snapshot',key,make_request(snapshot=str(uuid4())),'SNAPSHOT_CHANGED',409)
        error_probe('invalid_request',key,{**first,'session_id':'not-allowed'},'INVALID_REQUEST',400)
        report['complete']=True
    except Exception as exc:
        report['blocker']=str(exc)
    report['summary']={'queries_passed':sum(t['passed'] for t in report['queries']),'queries_total':len(report['queries']),
                       'errors_passed':sum(t['passed'] for t in report['errors']),'errors_total':len(report['errors'])}
    report['passed']=report['complete'] and all(report['checks'].values()) and all(t['passed'] for t in report['queries']+report['errors'])
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--url',default='http://127.0.0.1:8000');p.add_argument('--cache',type=Path);p.add_argument('--out',type=Path,default=Path.home()/'Desktop/PHASE2-DISCOVERY-AUDIT.json');args=p.parse_args()
    try:report=run(args)
    except Exception as exc:report={'complete':False,'passed':False,'blocker':str(exc)}
    args.out.parent.mkdir(parents=True,exist_ok=True);temp=args.out.with_suffix('.tmp');temp.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8');temp.replace(args.out)
    print(json.dumps({k:report[k] for k in ('complete','passed','summary','blocker') if k in report},indent=2));print(args.out)
    return 0 if report['passed'] else 1

if __name__=='__main__':sys.exit(main())
