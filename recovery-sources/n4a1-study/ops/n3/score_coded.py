"""Independent numerical and trace-table gates for each sealed block."""
import csv, datetime as dt, hashlib, json, math, statistics, struct, sys
from pathlib import Path
from fractions import Fraction
import xml.etree.ElementTree as ET
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guards import sha,need,write_json
import r2c_trace_analyze as T
from r2b_numeric import element_budget_check
from block import F,HERE,SCHEMAS

def epochs(text):
    return round(dt.datetime.fromisoformat(text.replace('Z','+00:00')).timestamp()*1e9)

def main():
    stage=Path(sys.argv[1]);conf=json.loads(Path(sys.argv[2]).read_text())
    ex=json.loads((stage/'exports.json').read_text()); exdir=stage/'exports'
    toc=ET.parse(exdir/'toc.xml').getroot().find('run/info/summary')
    origin=epochs(toc.findtext('start-date'))
    need(175<=float(toc.findtext('duration'))<=195,'coverage duration')
    samples={}; nums=[]; all_ids=set(); pids={}; scored=[]; events=[]; table_info=[]; markers={}
    reference=struct.unpack('<65536d',(F/'y.reference.f64').read_bytes())
    budget=json.loads((HERE/'r2b-numeric-budgets.json').read_text())['variants']['R2B-6']
    assets=json.loads((F/'fixture.json').read_text())['asset_files_sha256']
    aid=hashlib.sha256(''.join(n+'\0'+v+'\n' for n,v in sorted(assets.items())).encode()).hexdigest()
    for policy in [p for p in ex['policies'] if p != 'sham']:
        arm=stage/policy; pid=int((arm/'process').read_text()); need(pid not in pids,'reused PID')
        pids[pid]=policy
        effective='cpu-only' if policy=='explicit-alternative' else policy
        marks=list(csv.reader((arm/'markers.csv').open()))
        need([m[0] for m in marks]==['entry','prepare','ready','teardown','closed'],'phase markers')
        clocks=[epochs(w)-(int(b)+int(a))//2-origin for _,b,w,a in marks]
        u=max(abs(x-int(statistics.median(clocks))) for x in clocks)+max((int(a)-int(b))//2 for _,b,w,a in marks)+1_000_000
        need(u<=5_000_000,'clock uncertainty exceeds 5 ms')
        offset=int(statistics.median(clocks));markers[pid]=(offset,u)
        calls=list(csv.reader((arm/'calls.csv').open()));want=84
        need(len(calls)==want//2,'call count')
        hist=[];starts=set();sessions=set();digests=set()
        for i,seg,s,d in calls:
            j=sum(c['segment']==int(seg) for c in hist)
            raw=arm/('call-'+i+'.json');r=json.loads(raw.read_bytes())
            need(sha(raw)==s and r['pid']==pid and r['invocation_id'] not in all_ids,'receipt binding')
            need(r['candidate']==conf['head'] and r['jar_sha256']==conf['jar'] and r['bridge_sha256']==conf['library']
                 and r['artifact_sha256']==aid and r['bridge_abi']==2,'production build identity')
            need(r['status']=='OK' and r['profile']=='DEFAULT' and r['outcome']['valid_outputs'] and r['observer']['source']=='none','unobserved receipt')
            need(r['policy']['effective']==effective and r['policy']['cpu_alternative_authorized']==(policy=='explicit-alternative'),'requested policy')
            if policy=='explicit-alternative':need(r['policy']['requested']=='exclude-gpu','explicit alternative identity')
            if effective=='cpu-only':need(r['placement']['permitted_units']==['cpu'] and r['placement']['enforced_restriction']=='cpu-only','CPU enforcement')
            need(r['inputs']['x']==r['outputs']['y']==dict(bytes=131072,dtype='FLOAT16',shape=[1,128,512]),'redacted descriptors')
            need(r['transfers_delta']['bridgeBytesCopied']==262144 and r['transfers_delta']['javaBytesCopied']==262144,'B-1 copies')
            need('library_path' not in raw.read_text() and '/Users/' not in raw.read_text(),'receipt privacy')
            b=r['timing']['boundaries'];need(b['submit']<=b['await']<=b['output']<=b['complete'],'monotonic boundaries')
            all_ids.add(r['invocation_id']);starts.add(r['process_start']);sessions.add(r['session_id'])
            hist.append(dict(index=int(i),segment=int(seg),ordinal=int(j),begin=b['submit']+offset,end=b['output']+offset,
                             receipt_sha256=s,invocation_id=r['invocation_id'],session_id=r['session_id']))
            digests.add(d)
        need(len(starts)==len(sessions)==1 and 'unknown' not in starts,'process incarnation and session')
        need([h['index'] for h in hist]==list(range(len(hist))),'call sequence')
        schedule=json.loads((HERE.parents[1]/'schedules'/(ex['mode']+'.json')).read_bytes())
        expected=[-1]+[j for j,size in enumerate(schedule['labels']) for _ in range(size)]+[-2]
        need([c['segment'] for c in hist]==expected,'scheduled burst membership')
        need(len(digests)==1,'repeatability')
        for d in digests:
            f=arm/(d+'.bin');need(sha(f)==d and f.stat().st_size==131072,'retained array')
            vals=struct.unpack('<65536e',f.read_bytes());need(all(map(math.isfinite,vals)),'nonfinite output')
            budgets=budget['arms']['A' if effective=='cpu-only' else 'B']
            err=element_budget_check(vals,reference,Fraction(budgets['atol']),Fraction(budgets['rtol']))
            nums.append(dict(policy=policy,calls=len(hist),distinct=len(digests),finite=len(vals),digest=d,over=len(err['over']),
                       max_abs=err['worst'][0],minimum_slack=err['min_slack'][0],rms=err['rms'],rms_limit=float(budgets['rms_limit'])))
            need(not err['over'] and err['rms']<=float(budgets['rms_limit']),'R2B-6 numerical budget')
        need((arm/'admission.csv').read_text().splitlines()==['exclude-gpu,prepare,POLICY_REFUSED,0','require-neural-engine,prepare,POLICY_REFUSED,0'],'refusal stage')
        samples[pid]=hist
    procs=T.scan_processes(exdir/'processes.xml',pids)
    need(procs['complete'] and all(procs['listed'].values()),'process table coverage')
    sp={pid:[] for pid in pids};sampler={pid:0 for pid in pids}
    for tab in ex['tables']:
        path=exdir/tab['file'];need(sha(path)==tab['sha256'],'export digest')
        def choose(schema,mn,types):
            need(schema==tab['name'],'export schema')
            ix={k:i for i,k in enumerate(mn)}
            def callback(cells):
                def num(k):return T.cell_int(cells,ix.get(k))
                def string(k):return T.cell_str(cells,ix.get(k))
                pid=T.row_pid(cells,ix.get('process'),ix.get('thread'))
                if schema=='time-profile':
                    if pid in sampler:sampler[pid]+=1
                elif schema=='os-signpost':
                    if pid in pids and string('subsystem')=='com.apple.coreai' and string('category')=='DefaultProfiler':
                        ident=cells[ix['identifier']]
                        sp[pid].append(dict(t=num('time'),type=string('event-type'),ident=ident[1] if ident else None,
                            name=string('name'),msg=string('message')))
                else:
                    s=num('start');d=num('duration')
                    if s is not None and d is not None:
                        label=string('event-label')
                        kind=('prediction' if 'Prediction' in label else 'load' if 'Load' in label else
                              'compile' if 'Compile' in label else 'other') if schema=='ane-hw-intervals' else 'activity'
                        events.append(dict(schema=schema,kind=kind,s=s,e=s+d,owner=pids.get(pid,'system' if pid is None else 'other')))
            return callback
        data=T.scan_table(path,choose)
        need(data['complete'] and not data['ref_misses'] and data['schema']==tab['name'],'incomplete critical export '+tab['file'])
        table_info.append(dict(name=tab['name'],file=tab['file'],sha256=tab['sha256'],rows=data['rows'],columns=data['columns']))
    need(set(t['name'] for t in table_info)==set(SCHEMAS) and all(sampler.values()),'missing critical table or process samples')
    ane=[e for e in events if e['schema']=='ane-hw-intervals' and e['kind']=='prediction']
    def hits(seq,a,b):return sum(e['s']<b and a<e['e'] for e in seq)
    regions=[]
    for pid,policy in pids.items():
        hist=samples[pid];quality,pairs=T.pair_events(sorted(sp[pid],key=lambda v:v['t']),T.FE_EVENT)
        need(len(pairs)==len(hist) and not any(quality[k] for k in ('unpaired_begins','unpaired_ends','bad_order')),'Java Function Execute coverage '+policy)
        residuals=[s-h['begin'] for h,(s,e) in zip(hist,pairs)]
        # Independent wall clock mapping; no free fitted offset or matching on accelerator activity.
        clock_ok=all(h['begin']-5_000_000<=s<=e<=h['end']+5_000_000 for h,(s,e) in zip(hist,pairs))
        if ex['mode']=='rehearsal':need(clock_ok,'rehearsal clock mismatch')
        regions.append((pairs[0][0],pairs[-1][1]))
        for h,(s,e) in zip(hist,pairs):
            metals=[x for x in events if x['schema']=='metal-gpu-intervals' and x['owner']==policy]
            mps=[x for x in events if x['schema']=='mps-hw-intervals' and x['owner'] in (policy,'system')]
            scored.append(dict(**h,policy=policy,pid=pid,fe_start_ns=s,fe_end_ns=e,clock_ok=clock_ok,
                uncertainty_ns=markers[pid][1],ane_contained=sum(s<=a['s'] and a['e']<=e for a in ane),
                own_metal=hits(metals,s,e),mps_overlap=hits(mps,s,e),direct='unknown'))
    shifted=sum(hits(ane,s+15_000_000_000,e+15_000_000_000) for s,e in regions)
    idle=sum(hits(ane,a*10**9,b*10**9) for a,b in [(8,16),(65,75),(150,165)])
    write_json(stage/'summary.json',dict(mode=ex['mode'],numerical=nums,calls=scored,table_inventory=table_info,
        shifted_control_hits=shifted,idle_control_hits=idle,process_samples={pids[p]:v for p,v in sampler.items()},
        privacy='only own process identifiers; device events carry own/other/system scope',
        direct='unknown',source='Core AI Instruments 27.2'))
    write_json(stage/'device-rows.json',events)
    manifest={str(p.relative_to(stage)):sha(p) for p in sorted(stage.rglob('*')) if p.is_file() and
              ('capture.trace' not in p.parts) and p.name not in ['seal.json','validate.stdout','validate.stderr','output.stdout','output.stderr']}
    write_json(stage/'seal.json',manifest)
    print(json.dumps(dict(verdict='PASS',seal_sha256=sha(stage/'seal.json'),calls=len(scored))))
if __name__=='__main__':main()
