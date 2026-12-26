from pathlib import Path
from datetime import datetime
import csv,json,math,statistics,sys,xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'ops/n3'))
from guards import sha,need
import r2c_trace_analyze as T
from itertools import groupby
BASE=Path.home()/'DynamisNPU-N1/n4a-20261226'
RUN=next((BASE/'attempts').glob('*/runs/n4ap2-*'))
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=1,allow_nan=False)+'\n')
def quant(a):
 if not a:return None
 a=sorted(a)
 def q(p):
  i=(len(a)-1)*p;k=int(i);return a[k]+(a[min(k+1,len(a)-1)]-a[k])*(i-k)
 return dict(n=len(a),min=a[0],p05=q(.05),p25=q(.25),p50=q(.5),p75=q(.75),p95=q(.95),max=a[-1])
def wall(s):return round(datetime.fromisoformat(s.replace('Z','+00:00')).timestamp()*1e9)
def overlaps(e,w):return e[0]<w[1] and w[0]<e[1]
def table(path):
 seq=[]
 def choose(schema,mn,ty):
  need(schema=='ane-hw-intervals','ANE table'); ix={k:i for i,k in enumerate(mn)}
  def cb(c):
   a=T.cell_int(c,ix['start']);d=T.cell_int(c,ix['duration']);lab=T.cell_str(c,ix['event-label'])
   if a is not None and d is not None:seq.append((a,a+d,'prediction' if 'Prediction' in lab else 'load' if 'Load' in lab else 'compile' if 'Compile' in lab else 'other'))
  return cb
 info=T.scan_table(path,choose);need(info['complete'] and info['ref_misses']==0,'ANE XML incomplete')
 return seq
def run(stage):
 d=json.loads((stage/'summary.json').read_bytes());ex=stage/'exports'
 seal=json.loads((stage/'seal.json').read_bytes())
 for p in [stage/'summary.json',ex/'toc.xml',*ex.glob('ane-hw*.xml'),*ex.glob('os-signpost*.xml')]:
  need(sha(p)==seal[str(p.relative_to(stage))],'sealed source mismatch')
 origin=wall(ET.parse(ex/'toc.xml').getroot().findtext('run/info/summary/start-date'))
 event=table(next(ex.glob('ane-hw*.xml')));pred=[e[:2] for e in event if e[2]=='prediction']
 groups={};phases=[];unique=set();stats=[];overlap_count=contained_count=0;alls=[]
 for row in d['numerical']:
  policy=row['policy'];arm=stage/policy;calls=[r for r in d['calls'] if r['policy']==policy]
  marks=list(csv.reader((arm/'markers.csv').open()))
  need(sha(arm/'markers.csv')==seal[policy+'/markers.csv'],'marker seal')
  clocks=[wall(s)-(int(b)+int(a))//2-origin for _,b,s,a in marks]
  off=int(statistics.median(clocks));res=max(abs(x-off) for x in clocks);half=max((int(a)-int(b))//2 for _,b,_,a in marks);u=res+half+1000000
  times={k:int(a)+off for k,_,_,a in marks}
  phases.extend([(times['entry'],times['ready'],'prepare/'+policy),(times['teardown'],times['closed'],'teardown/'+policy)])
  overall=(calls[0]['fe_start_ns'],calls[-1]['fe_end_ns']);phases.append((overall[0],overall[1],'process-gap/'+policy));phases.append((overall[0]+15*10**9,overall[1]+15*10**9,'shifted/'+policy))
  if len(calls)>1:
   for seg,rr in groupby(calls,key=lambda x:x['segment']):
    rr=list(rr);phases.insert(0,(rr[0]['fe_start_ns'],rr[-1]['fe_end_ns'],'burst-gap/'+policy))
  jlen=[];flen=[];hit_calls=0
  for c in calls:
   f=(c['fe_start_ns'],c['fe_end_ns']);phases.insert(0,(f[0],f[1],'FE/'+policy));alls.append((policy,c['index'],*f,c['begin'],c['end'],u))
   touched={k for k,e in enumerate(pred) if overlaps(e,f)};contained={k for k in touched if f[0]<=pred[k][0] and pred[k][1]<=f[1]}
   need(len(contained)==c['ane_contained'] and u==c['uncertainty_ns'],'sealed count/clock disagreement')
   overlap_count+=len(touched);contained_count+=len(contained);unique|=touched;hit_calls+=bool(contained)
   flen.append((f[1]-f[0])/1000);jlen.append((c['end']-c['begin'])/1000)
  stats.append(dict(policy=policy,clock_offsets_ns=clocks,residual_ns=res,max_half_bracket_ns=half,fixed_allowance_ns=1000000,uncertainty_ns=u,
    fe_us=quant(flen),java_us=quant(jlen),contained_calls=hit_calls,calls=len(calls)))
 idle=[(a*10**9,b*10**9,'idle') for a,b in [(8,16),(65,75),(150,165)]]
 for e in pred:
  label=next((s for a,b,s in phases+idle if overlaps(e,(a,b))),'outside')
  groups.setdefault(label,[]).append(e)
 summary={k:dict(duration_us=quant([(e-s)/1000 for s,e in v]),gap_us=quant([(v[i][0]-v[i-1][1])/1000 for i in range(1,len(v))])) for k,v in groups.items()}
 idle_hits=[e for e in pred if any(overlaps(e,(a,b)) for a,b,_ in idle)]
 first_pref=min((f[2] for f in alls if f[0]=='prefer-neural-engine'),default=None)
 return dict(original=stage.name,policies=stats,prediction_events=len(pred),event_classes={k:sum(x[2]==k for x in event) for k in sorted({e[2] for e in event})},
  overlap_pairs=overlap_count,contained_pairs=contained_count,distinct_overlaps=len(unique),unmatched=len(pred)-len(unique),
  idle_count=len(idle_hits),idle_last_to_preferred_s=(first_pref-max(e[1] for e in idle_hits))/1e9 if idle_hits and first_pref is not None else None,
  groups=summary,ane_rows=event,windows=alls,phase_windows=phases+idle)
if __name__=='__main__':
 dest=Path(sys.argv[1])
 for block in ['TraceProof','BlockAB','BlockBA']:
  r=run(RUN/block);write(dest/(block+'.json'),r)
  print(block,r['prediction_events'],r['contained_pairs'],r['unmatched'],r['idle_count'],[(k,x['duration_us']['p50']) for k,x in r['groups'].items()])
