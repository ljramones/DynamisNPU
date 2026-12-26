"""Portable controls. Synthetic cases exercise the verifier; no device work is performed."""
import copy, json, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from evidence import BIND, classify, sha

def cases():
    r = {k:'synthetic-'+k for k in BIND}
    r.update(schema='dynamisnpu.prediction/2',status='OK',pid=1234,
             timing={'boundaries':dict(submit=100, output=400, receipt_snapshot=405)})
    raw = json.dumps(r).encode()
    event = dict(r, event_id='synthetic-1',source='synthetic-device-event',kind='prediction',
                 device='ane',uncertainty_ns=1,start_ns=110,end_ns=390)
    o = dict(schema='dynamisnpu.observer/1',binding=dict(r,receipt_sha256=sha(raw)),
             receipt_set_sha256=[sha(raw)],clock='aligned-to-receipt-nanoseconds',
             controls_clean=True,state='complete',coverage_complete=True,events=[event])
    results={}
    def check(name, expected, change=lambda x:None, trusted=False, cohort=None):
        changed=copy.deepcopy(o)
        change(changed)
        group=[raw] if cohort is None else cohort
        changed['receipt_set_sha256']=sorted(sha(item) for item in group)
        verdict=classify(raw, group, changed, trusted)
        if verdict['evidence'] != expected or verdict['requirement']!='unmet':
            raise ValueError((name,expected,verdict))
        results[name]=verdict['evidence']
    for k in BIND:
        check('wrong-'+k,'quarantine-binding',lambda x:x['binding'].update({k:'other'}))
    check('digest','quarantine-binding',lambda x:x['binding'].update(receipt_sha256='0'*64))
    check('synthetic-only','synthetic-attribution',trusted=True)
    check('synthetic-input-in-production','unsupported-source')
    check('legacy O-5 overlap','temporal-overlap-only',lambda x:x['events'][0].update(source='ane-hw-intervals',pid=None))
    check('historical O-3 no rows','no-detection',lambda x:x.update(events=[]))
    check('ambiguous background','ambiguous-background',lambda x:(x.update(controls_clean=False),x['events'][0].update(source='ane-hw-intervals')))
    check('reused PID','quarantine-event-identity',lambda x:x['events'][0].update(process_start='old'),True)
    check('shifted','quarantine-window',lambda x:x['events'][0].update(start_ns=0),True)
    check('uncertainty','quarantine-uncertainty',lambda x:x['events'][0].update(uncertainty_ns=5000001),True)
    check('unknown-device','unknown-device',lambda x:x['events'][0].update(device='unknown'),True)
    check('load-only','non-prediction',lambda x:x['events'][0].update(kind='load'),True)
    check('observer-failed','incomplete-observer',lambda x:x.update(state='failed'),True)
    check('partial-export','incomplete-observer',lambda x:x.update(coverage_complete=False),True)
    check('duplicated-event','quarantine-duplicate',lambda x:x['events'].append(x['events'][0]),True)
    check('duplicated-invocation','quarantine-cohort',cohort=[raw,raw])
    check('overlap','quarantine-overlap',cohort=[raw,json.dumps(dict(r,invocation_id='other')).encode()])
    check('mixed-synthetic','synthetic-attribution',lambda x:x['events'].append(dict(event,event_id='2',device='gpu')),True)
    missing=classify(raw,[raw],None)
    assert missing['evidence']=='missing-observer' and missing['requirement']=='unmet'
    results['absent']=missing['evidence']
    return raw, o, results

if __name__=='__main__':
    raw,observer,results=cases()
    if len(sys.argv)==2:
        p=Path(sys.argv[1]);p.mkdir(exist_ok=True,parents=True)
        members={'receipt.json':raw,'observer.json':json.dumps(observer,indent=2).encode()}
        for name,data in members.items():(p/name).write_bytes(data)
        (p/'manifest.json').write_text(json.dumps(dict(target='receipt.json',observer='observer.json',
            receipts=['receipt.json'],members={name:sha(data) for name,data in members.items()}),indent=2))
    print(json.dumps(results,indent=2))
