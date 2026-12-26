from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,time,xml.etree.ElementTree as ET
lab=Path.home()/'DynamisNPU-N1/n4a1-20261226';study=lab/'study'
old=next(lab.glob('attempts/*/runs/*/Code1'))
out=lab/'recovered'/old.parent.name/'Code1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def need(x,w):
 if not x:raise ValueError(w)
need('CLOSED | INCOMPLETE' in (Path.home()/'Dynamis/AI-extra/split-work/benchmark-reservations/N4a1-20261226T1720-0500-a1.txt').read_text(),'closed first window')
gate=subprocess.check_output([Path.home()/'DynamisNPU-N1/tools/gate.sh','n4a1-export-recovery'],text=True);need(json.loads(gate)['verdict']=='CLEAR','host gate')
os.umask(0o077)
if out.exists():raise ValueError('recovery destination exists')
out.parent.mkdir(parents=True,exist_ok=True)
shutil.copytree(old,out,symlinks=True,copy_function=os.link,ignore=shutil.ignore_patterns('capture.trace','status.json','validate.*'))
base=out/'exports';toc=ET.parse(base/'toc.xml').getroot().find("run[@number='1']")
need(toc.findtext('info/summary/end-reason')=='Time limit reached','natural save')
items=[]
stdout=(old/'output.stdout').read_text()
for name in ['ane-hw-intervals','os-signpost','metal-gpu-intervals','mps-hw-intervals','time-profile']:
 for i,t in enumerate(toc.findall('data/table'),1):
  if t.get('schema')!=name or (name=='os-signpost' and not (t.get('category')=='DefaultProfiler' or 'pointsofinterest' in str(t.attrib).lower() or 'org.dynamis.n4a1' in str(t.attrib))):continue
  fn=name+'-'+str(i)+'.xml';p=base/fn
  need(p.is_file() and ('Finished export to the file: '+str(old/'exports'/fn)) in stdout,'native successful export '+fn)
  with p.open('rb') as f:f.seek(-32,2);need(b'</trace-query-result>' in f.read(),'XML trailer')
  items.append(dict(name=name,file=fn,sha256=sha(p),clock=(name=='os-signpost' and t.get('category')!='DefaultProfiler')))
need(len(items)>=5 and set(x['name'] for x in items)=={'ane-hw-intervals','os-signpost','metal-gpu-intervals','mps-hw-intervals','time-profile'},'inventory')
(out/'exports.json').write_text(json.dumps(dict(mode='Code1',tables=items,policies=['cpu-only','sham','prefer-neural-engine'],elapsed_s=None,source='recovered from original successful native export acknowledgements')))
(out/'recovery.json').write_text(json.dumps(dict(source=old.parent.name,source_capture='Code1/capture.trace',reused_original_trace=True,model_reexecution=False,gate=json.loads(gate)['toronto'],raw_counts_seal=sha(old/'blind/counts.json'))))
result=subprocess.check_output(['/usr/bin/python3','-IB',study/'research/verify_stage.py',out,'Code1'],text=True)
need(json.loads(result)['verdict']=='PASS','original qualification gate')
print(result)
