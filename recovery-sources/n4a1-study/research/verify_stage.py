import csv,datetime,hashlib,json,re,statistics,subprocess,sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'research'));sys.path.insert(0,str(ROOT/'ops/n3'))
from guards import need,sha,write_json
import r2c_trace_analyze as T
from clockfit import fit
from historical import quant,table,overlaps
def pulse_rows(stage,ex,own):
    out={p:{} for p in own}
    for tab in ex['tables']:
        if tab['name']!='os-signpost' or not tab.get('clock'):continue
        def choose(schema,mn,ty):
            ix={k:i for i,k in enumerate(mn)}
            def cb(c):
                def val(k):return T.cell_str(c,ix.get(k))
                pid=T.row_pid(c,ix.get('process'),ix.get('thread'))
                if pid not in own or val('subsystem')!='org.dynamis.n4a1' or 'N4aClock' not in val('name'):return
                m=re.search(r'sample\s*=\s*([0-9]+)',val('message'))
                if m:out[pid].setdefault(int(m.group(1)),[]).append(T.cell_int(c,ix.get('time')))
            return cb
        info=T.scan_table(stage/'exports'/tab['file'],choose);need(info['complete'] and not info['ref_misses'],'incomplete signposts')
    return out
def main():
    stage=Path(sys.argv[1]);mode=sys.argv[2]
    ex=json.loads((stage/'exports.json').read_bytes())
    code=mode not in ('AB','BA')
    score=ROOT/'ops/n3'/('score_coded.py' if code else 'score.py')
    result=json.loads(subprocess.check_output([sys.executable,'-IB',score,stage,ROOT/'freeze.json']))
    need(result['verdict']=='PASS','numerical/FE export gate')
    if code:
        sch=json.loads((ROOT/'schedules'/(mode+'.json')).read_bytes())
        from blind import extract
        blind=stage/'blind';raw=(blind/'counts.json').read_bytes();data=json.loads(raw);seal=json.loads((blind/'seal.json').read_bytes())
        need(sha(blind/'counts.json')==seal['counts_sha256'] and sha(blind/'grid.json')==data['grid_sha256'] and sha(blind/'stream.csv')==data['stream_sha256'],'sealed blind counts')
        grid=json.loads((blind/'grid.json').read_bytes());rows=list(csv.reader((blind/'stream.csv').open()))
        need(extract(grid,rows)==data['counts'],'blind replay')
        own={int((stage/r/'process').read_text()):r for r in sch['roles']}
        signs=pulse_rows(stage,ex,own);clk={};delivery={};summary=json.loads((stage/'summary.json').read_bytes())
        for pid,r in own.items():
            arm=stage/r;pulses=list(csv.reader((arm/'pulse.csv').open()));pairs=[]
            for j,a,b in pulses:
                v=signs[pid].get(int(j),[])
                if len(v)==1:pairs.append(dict(id=int(j),a=int(a),b=int(b),trace=v[0]))
            q=fit(pairs);q['pairs']=pairs;clk[r]=q
            actual=[[int(x) for x in row] for row in csv.reader((arm/'delivery.csv').open())]
            need([x[0] for x in actual]==list(range(16)),'slot coverage')
            need([x[-1] for x in actual]==([0]*16 if r=='sham' else sch['labels']),'actual burst sizes')
            planned=json.loads((stage/'grid-epoch.json').read_bytes())[sch['roles'].index(r)]
            need([x[1] for x in actual]==planned,'frozen planned timestamps')
            delivery[r]=dict(valid=all(0<=a-t<=15_000_000 and z<=t+180_000_000 for j,t,a,z,n in actual),
                signed_late_ns=[a-t for j,t,a,z,n in actual],end_offset_ns=[z-t for j,t,a,z,n in actual],delivered=[n for j,t,a,z,n in actual])
            if r=='sham':need(not list(arm.glob('call-*.json')),'sham execution')
            if q['valid'] and r!='sham':
                bursts=[x for x in summary['calls'] if x['policy']==r]
                hw=[(int(a),int(b)) for a,b in rows];mapped=[];unique=0
                for x in bursts:
                    receipt=json.loads((arm/('call-%d.json'%x['index'])).read_bytes());b=receipt['timing']['boundaries']
                    mapped.append((b['submit']+q['offset_ns'],b['output']+q['offset_ns']))
                for a,b in hw:
                    opts=[i for i,(l,h) in enumerate(mapped) if l<=a-q['bound_ns'] and b+q['bound_ns']<=h]
                    if len(opts)==1 and sum(overlaps((a-q['bound_ns'],b+q['bound_ns']),w) for w in mapped)==1:unique+=1
                q['time_unique_events']=unique
        write_json(stage/'clock-validation.json',clk);write_json(stage/'delivery-audit.json',delivery)
    index={str(p.relative_to(stage)):sha(p) for p in sorted(stage.rglob('*')) if p.is_file() and 'capture.trace' not in p.parts and p.name not in ['validate.stdout','validate.stderr','status.json','research-seal.json']}
    write_json(stage/'research-seal.json',index)
    print(json.dumps(dict(verdict='PASS',seal=sha(stage/'research-seal.json'),stage=mode)))
if __name__=='__main__':main()
