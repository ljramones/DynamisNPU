"""Independently evaluate frozen raw files, input descriptors, process identities and counters."""
import csv, json, math, struct, sys, hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guards import need,sha,write_json
from n0_evaluate import evaluate_process,load_constants
H=Path(__file__).resolve().parent
def read(p): return json.loads(p.read_text())
def values(p,fmt): return list(struct.unpack('<'+fmt,p.read_bytes()))
def compare(a,b):
    need(len(a)==len(b),'element count')
    finite=all(math.isfinite(n) for n in a+b)
    need(finite,'nonfinite output')
    first=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),None)
    absolute=[abs(x-y) for x,y in zip(a,b)]
    relative=[e/abs(y) if y else (math.inf if e else 0) for e,y in zip(absolute,b)]
    rel=max(relative)
    return dict(first_difference=first,max_abs=max(absolute),max_rel=rel if math.isfinite(rel) else 'infinity',
                nonfinite=0,elements=len(a))
def validate_call(r,meta,policy,expected,status,inp):
    need(r['candidate']==meta['head'] and r['jar_sha256']==meta['jar'] and r['bridge_sha256']==meta['library'] and r['bridge_abi']==2,'receipt candidate/build')
    need(r['artifact_sha256']==meta['asset'] and r['function']=='main','model identity')
    placement=r['placement']
    need(placement['requested_policy']==policy and placement['observed_placement']=='unknown' and
         placement['fallback_permitted']==(policy!='cpu-only') and placement['specialization_source'] in ('cache','specialized'),'placement policy')
    need(placement['enforced_restriction']==('cpu-only' if policy=='cpu-only' else 'none'),'restriction')
    need(r['status']==status and r['stage']==('complete' if status=='OK' else 'validation'),'outcome')
    delta=r['transfers_delta']; before=r['transfers_before'];after=r['transfers_after']
    need(all(after[k]-before[k]==v for k,v in delta.items()),'delta reconciliation')
    if status=='OK':
        need(r['inputs']['x']==dict(shape=[1,16,64],dtype='FLOAT32',bytes=4096,sha256=inp),'input transport')
        need(delta['attempts']==delta['completed']==3 and delta['javaBytesCopied']==delta['bridgeBytesCopied']==6208 and delta['heapBytesAllocated']==2112,'byte totals')
        need(set(r['outputs'])=={'y','top'},'output names')
        for name,d in expected.items():
            o=r['outputs'][name]
            need(o['sha256']==d and o['bytes']==(2048 if name=='y' else 64) and o['dtype']==('FLOAT32' if name=='y' else 'INT32')
                 and o['shape']==([1,16,32] if name=='y' else [1,16,1]),'output identity '+name)
    else: need(r['outputs']=={} and not any(delta.values()),'stale success or pre-submit transfer')
def metrics(root,fixture,arm,dirs,rows):
    ref=values(fixture/'y.reference.f64','512d'); topref=values(fixture/'top.reference.i32','16i')
    base=dirs[0][1]
    raw=values(base/'y.bin','512f')
    with (root/(arm+'-scores.csv')).open('x') as f:
        w=csv.writer(f);w.writerow(['index','golden','swift','java'])
        java=values(dirs[-1][1]/'y.bin','512f')
        w.writerows((i,ref[i],raw[i],java[i]) for i in range(512))
    for name,p in dirs:
        y=values(p/'y.bin','512f'); top=values(p/'top.bin','16i')
        same=all((p/n).read_bytes()==(base/n).read_bytes() for n in ('y.bin','top.bin'))
        row=dict(arm=arm,run=name,bitwise=same,agreement=compare(y,raw),golden=compare(y,ref),
                 winners=top,reference_winners=topref,exact_winners=sum(x==y for x,y in zip(top,topref)),
                 y_sha256=sha(p/'y.bin'),top_sha256=sha(p/'top.bin'))
        rows.append(row)
        need(same and top==topref,'cross-route/repeat or golden-winner mismatch '+name)
def main(freeze,out):
    meta=read(freeze);fixture=out/'fixture'
    c,ch=load_constants(str(H/'n04-constants.json'))
    need(sha(H/'n0_evaluate.py')==meta['evaluator'] and ch==meta['constants'],'historical evaluator')
    calls=read(out/'processes.json')
    need(len(calls)==23 and len({c['pid'] for c in calls})==23 and all(c['exit']==0 for c in calls),'fresh processes')
    ids=set();rows=[];ledgers=[];loads=[]
    for arm in ('A','B'):
        root=out/arm; policy=c['arms'][arm]['policy']; dirs=[]
        for k in ['historic']+['swift-'+str(i) for i in range(6)]:
            d=root/k; n=read(d/'native-report.json')
            if k!='historic':
                need(n['precision']=='provider default' and n['load_path']=='cache-then-specialize' and n['specialization_source'] in ('cache','specialized'),'Swift load path')
                need(n['inputs'][0]['readback_equal'] and n['inputs'][0]['dtype']=='float32','Swift input readback')
            loads.append([arm,k,n.get('specialization_source','unknown'),n.get('load_path','automatic')])
            report=evaluate_process(c,ch,str(fixture),arm,str(d),arm+'-'+k,0,c['binary_sha256'] if k=='historic' else None)
            write_json(d/'evaluation.json',report);need(report['verdict']=='pass','N0 evaluator '+k+' '+str(report['caught_by']))
            dirs.append((k,d))
        for i in range(3):
            process=root/('java-'+str(i))
            want_pid=next(r['pid'] for r in calls if r['id']==arm+'-java-'+str(i))
            need(int((process/'process').read_text())==want_pid,'Java process receipt')
            for j in range(2):
                d=process/('prep-'+str(j));name='java-%d-%d'%(i,j)
                need((d/'closed').is_file(),'missing teardown')
                correct={n:sha(d/(n+'.bin')) for n in ('top','y')}
                last=None
                for k,status in [('first','OK'),('missing','INVALID_ARGUMENT'),('wrong-type','TYPE_MISMATCH'),('wrong-shape','SHAPE_MISMATCH'),('alternate','OK'),('repeat','OK')]:
                    r=read(d/(k+'.json'));inv=r['invocation_id'];need(inv not in ids,'duplicate invocation');ids.add(inv)
                    expected=correct if k!='alternate' else {n:v['sha256'] for n,v in r['outputs'].items()}
                    if k=='alternate': need(expected['y']!=correct['y'],'alternate stale')
                    validate_call(r,meta,policy,expected,status,sha(fixture/'x.f32') if k!='alternate' else hashlib.sha256(bytes(4096)).hexdigest())
                    if last is not None:
                        gap={a:r['transfers_before'][a]-v for a,v in last.items()}
                        need(all(v==(1 if k=='missing' and a=='refused' else 0) for a,v in gap.items()),'inter-call cumulative mismatch')
                    last=r['transfers_after']
                    ledgers.append([arm,name,k,inv,status,r['transfers_before'],r['transfers_delta'],last])
                bridge=read(d/'bridge.json')
                need(bridge['completed_runs']==3 and bridge['failed_runs']==0 and bridge['input_bytes_copied']==12288 and bridge['output_bytes_copied']==6336,'native cumulative bytes')
                p=r['placement'];loads.append([arm,name,p['specialization_source'],'cache-then-specialize'])
                report=dict(fixture=c['fixture_id'],function=r['function'],policy=policy,requested_allowed_kinds=p['permitted_units'],
                            requested_preferred_kind=None if p['preferred_unit']=='none' else p['preferred_unit'],
                            inputs=[dict(name=n,shape=v['shape'],bytes_in=v['bytes']) for n,v in bridge['inputs'].items()],
                            outputs=[dict(name=n,scalar_type=r['outputs'][n]['dtype'].lower(),shape=v['shape'],bytes_out=v['bytes'],strides_elements=v['native_strides_elements']) for n,v in bridge['outputs'].items()])
                write_json(d/'native-report.json',report) # N0 format projection of actual Java and native bridge records
                evaluated=evaluate_process(c,ch,str(fixture),arm,str(d),arm+'-'+name,0)
                write_json(d/'evaluation.json',evaluated);need(evaluated['verdict']=='pass','Java N0 '+str(evaluated['caught_by']))
                dirs.append((name,d))
        metrics(out,fixture,arm,dirs,rows)
    resources=list(csv.DictReader((out/'consumer/resource.stdout').open()))
    need([int(r['cycle']) for r in resources]==list(range(-2,51)),'50-cycle completeness')
    for r in resources:
        need(int(r['java_copy'])==int(r['bridge_copy'])==6208,'resource bytes')
    write_json(out/'numerical.json',rows);write_json(out/'accounting.json',ledgers);write_json(out/'preparations.json',loads)
    return dict(verdict='PASS',numerical_rows=len(rows),invocations=len(ids),resource_measured=50)
if __name__=='__main__':
    try: print(json.dumps(main(Path(sys.argv[1]),Path(sys.argv[2]))))
    except Exception as e:
        print(json.dumps(dict(verdict='FAIL',error=str(e))));raise
