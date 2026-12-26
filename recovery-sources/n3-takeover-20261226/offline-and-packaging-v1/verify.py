"""Run with Python 3.9+. Optional --base names a local repository containing the accepted N2 commit."""
from pathlib import Path
from fractions import Fraction
import argparse,csv,hashlib,json,math,os,struct,subprocess,tempfile
P=Path(__file__).resolve().parent
def need(x,why):
    if not x: raise ValueError(why)
def digest(b): return hashlib.sha256(b).hexdigest()
def read(p): return json.loads((P/p).read_text())
def run(*args,cwd=None): return subprocess.check_output(list(args),cwd=cwd,text=True).strip()
def verify(base=None):
    manifest=read('checksums.json');actual={p.relative_to(P).as_posix() for p in P.rglob('*') if p.is_file()}
    need(actual==set(manifest)|{'checksums.json'},'member inventory')
    for n,h in manifest.items(): need(digest((P/n).read_bytes())==h,n)
    ids=read('evidence/identities.json'); nums=read('evidence/numerical.json')
    counts={};numbers={}
    for arm,atol,rtol in [('A','0.0001','0'),('B','0.035','0.0005')]:
        with (P/('evidence/'+arm+'-scores.csv')).open() as fp: rows=list(csv.DictReader(fp))
        need([int(r['index']) for r in rows]==list(range(512)),'score inventory')
        java=[float(r['java']) for r in rows];swift=[float(r['swift']) for r in rows];ref=[float(r['golden']) for r in rows]
        need(all(math.isfinite(x) for x in java+swift+ref),'finite')
        packed=struct.pack('<512f',*java);need(packed==struct.pack('<512f',*swift),'direct agreement')
        need(all(abs(Fraction(x)-Fraction(y))<=Fraction(atol)+Fraction(rtol)*abs(Fraction(y)) for x,y in zip(java,ref)),'golden tolerance')
        errs=[abs(x-y) for x,y in zip(java,ref)];rels=[v/abs(y) if y else (math.inf if v else 0) for v,y in zip(errs,ref)]
        group=[r for r in nums if r['arm']==arm];need(len(group)==13,'route count')
        for r in group:
            need(r['bitwise'] and r['agreement']['max_abs']==0 and r['golden']['max_abs']==max(errs) and r['golden']['max_rel']==max(rels),'numerical summary')
            need(r['y_sha256']==digest(packed) and r['top_sha256']==digest(struct.pack('<16i',*r['winners'])),'route output digests')
            need(r['winners']==r['reference_winners'] and len(r['winners'])==16 and all(java[i*32+k]==max(java[i*32:i*32+32]) for i,k in enumerate(r['winners'])),'winners')
        numbers[arm]=dict(max_abs=max(errs),max_rel=max(rels),winners=16,rows=len(group))
    call_ids=set(); ledger=read('evidence/accounting.json');successes=0
    for arm,session,k,uid,status,before,delta,after in ledger:
        need(uid not in call_ids and all(after[x]-before[x]==v for x,v in delta.items()),'unique call and delta')
        call_ids.add(uid)
        outcome=read('receipts/'+arm+'/'+session+'/'+k+'.json')
        need(outcome['invocation_id']==uid and outcome['status']==status and outcome['jar_sha256']==ids['jar'] and outcome['candidate']==ids['head'] and outcome['transfers_after']==after and outcome['transfers_delta']==delta,'receipt')
        if status=='OK':
            successes+=1;need(delta['javaBytesCopied']==delta['bridgeBytesCopied']==6208 and delta['completed']==3,'successful transfer')
        else: need(not any(delta.values()) and not outcome['outputs'],'refusal')
        counts[(arm,session)]=after
    need(len(call_ids)==72 and successes==36 and len(counts)==12,'matrix coverage')
    for (arm,session),a in counts.items():
        native=read('receipts/'+arm+'/'+session+'/bridge.json')
        need(a['bridgeBytesCopied']==native['input_bytes_copied']+native['output_bytes_copied']==18624 and a['refused']==1,'native reconciliation')
    resource=list(csv.DictReader((P/'evidence/resource-deltas.csv').open()));need(len(resource)==53,'resource series')
    measured=[r for r in resource if int(r['cycle'])>0]
    need(len(measured)==50 and all(int(r['physical_growth_bytes'])<268435456 and int(r['fd_growth'])<=32 and int(r['temp_file_growth'])<=512 and int(r['temp_growth_bytes'])<134217728 for r in measured),'resource budgets')
    for r in read('evidence/timeline.json'):
        v=r['restoration'];need(v['listeners_initial']==v['listeners_now']==5 and v['lock_identity_ok'] and not any(v[k] for k in ('driver_wake_assertion_alive','lock_holders','marker_present','owned_processes_alive','runners_not_running')) and r['closure_verified'],'restoration')
    tree='requires local N2 base'
    if base:
        with tempfile.TemporaryDirectory() as tmp:
            run('git','clone','-q','--no-checkout','--no-local',str(Path(base).resolve()),tmp)
            run('git','remote','set-url','--push','origin','DISABLED',cwd=tmp)
            run('git','checkout','-q','--detach',ids['base_commit'],cwd=tmp)
            need(run('git','rev-parse','HEAD^{tree}',cwd=tmp)==ids['base_tree'],'baseline tree')
            run('git','apply','--index',str(P/'source/incremental.patch'),cwd=tmp)
            tree=run('git','write-tree',cwd=tmp);need(tree==ids['tree'],'candidate tree')
    return dict(verified_files=len(manifest),candidate_tree=tree,numerical=numbers,receipts=len(call_ids),successful=successes,
                resource_cycles=len(measured),total_exclusive_seconds=sum(r['exclusive_seconds'] for r in read('evidence/timeline.json')))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--base');print(json.dumps(verify(ap.parse_args().base),indent=2))
