"""Measurement extension of the sealed N4a natural-save recorder."""
from pathlib import Path
import sys,time,json,os,shutil,subprocess,uuid,csv
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'ops/n3'));sys.path.insert(0,str(ROOT/'research'))
from block import Notifier,SCHEMAS,F,run,export
from guards import sha,need,write_json
from historical import table,wall
def main():
 stage=Path(sys.argv[1]);mode=sys.argv[2]
 meta=json.loads((ROOT/'freeze.json').read_bytes())
 jar=Path(meta['jar_path']);jdk=Path(meta['jdk'])/'bin'
 need(os.environ.get('N4aP2_TOKEN') and sha(jar)==meta['jar'] and sha(meta['lib_path'])==meta['library'],'P2 and exact production build')
 for k,v in meta['fixture_files'].items():need(sha(F/k)==v,'fixture '+k)
 if mode in ('AB','BA'):
  # Identical recorder, consumer, launch offsets, gaps, controls, scoring and artifact to N4a.
  os.execv(sys.executable,[sys.executable,'-IB',str(ROOT/'ops/n3/block.py'),str(ROOT/'freeze.json'),str(jar),meta['lib_path'],meta['repo'],str(stage),mode])
 d=json.loads((ROOT/'schedules'/(mode+'.json')).read_bytes());trace=stage/'capture.trace'
 need(shutil.disk_usage(stage).free>35_000_000_000,'disk reserve')
 key='org.dynamis.n4a1.'+uuid.uuid4().hex
 listener=Notifier(key);env=dict(os.environ)
 for k in ['CFFIXED_USER_HOME','XDG_CACHE_HOME']:env.pop(k,None)
 start=time.monotonic()
 with (stage/'recorder.private.log').open('xb') as log:
  args=['/usr/bin/xcrun','xctrace','record','--template','Core AI','--instrument','Points of Interest','--all-processes','--time-limit','180s','--output',str(trace),'--notify-tracing-started',key]
  proc=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,env=env)
  try:
   need(listener.wait(35) is not None and proc.poll() is None,'recorder acknowledgement')
   mono=time.monotonic();epoch=time.time_ns()
   write_json(stage/'started.json',dict(mode=mode,recorder_pid=proc.pid,epoch_ns=epoch,latency_s=mono-start))
   groups=[[epoch+int(sec*1e9)+ms*1000000 for ms in d['offsets_ms']] for sec in d['start_s']]
   write_json(stage/'grid-epoch.json',groups)
   for role,sec,grid in zip(d['roles'],d['start_s'],groups):
    t=stage/(role+'.private.csv')
    t.write_text(''.join('%d,%d\n'%(a,n) for a,n in zip(grid,d['labels'])))
    time.sleep(max(0,mono+sec-5-time.monotonic()));need(proc.poll() is None,'recorder exited early')
    run([jdk/'java','-Xmx160m','--enable-native-access=ALL-UNNAMED,org.dynamisengine.npu','--module-path',jar,
     '--add-modules','org.dynamisengine.npu','-cp',ROOT/'research','CodedConsumer',F,role,stage/role,ROOT/'research/libN4aClock.dylib',t],27)
   need(proc.wait(timeout=max(1,mono+340-time.monotonic()))==0 and time.monotonic()-mono>=175,'short trace or unclean save')
  finally:
   listener.cancel()
   if proc.poll() is None:
    proc.terminate()
    try:proc.wait(timeout=12)
    except subprocess.TimeoutExpired:proc.kill();proc.wait()
 out=stage/'exports';out.mkdir()
 export(trace,out,None,'toc.xml',env)
 r=ET.parse(out/'toc.xml').getroot().find("run[@number='1']")
 need(r is not None and r.findtext('info/summary/end-reason')=='Time limit reached','natural termination')
 origin=wall(r.findtext('info/summary/start-date'))
 export(trace,out,'/trace-toc/run[@number="1"]/processes','processes.xml',env)
 items=[];tables=r.findall('data/table')
 for name in ['ane-hw-intervals','os-signpost','metal-gpu-intervals','mps-hw-intervals','time-profile']:
  matches=[(i,t) for i,t in enumerate(tables,1) if t.get('schema')==name and (name!='os-signpost' or t.get('category')=='DefaultProfiler' or 'pointsofinterest' in str(t.attrib).lower() or 'org.dynamis.n4a1' in str(t.attrib))]
  need(matches,'missing required table '+name)
  for i,t in matches:
   dest=name+'-'+str(i)+'.xml';export(trace,out,'/trace-toc/run[@number="1"]/data/table[%d]'%i,dest,env)
   items.append(dict(name=name,file=dest,sha256=sha(out/dest),clock=t.get('category')!='DefaultProfiler' and name=='os-signpost'))
  if name=='ane-hw-intervals':
   vault=stage/'blind';vault.mkdir()
   ev=[e[:2] for e in table(out/matches_name(items,name)) if e[2]=='prediction']
   with (vault/'stream.csv').open('x') as f:csv.writer(f).writerows(ev)
   grid=[[[a-origin,a-origin+180000000] for a in group] for group in groups]
   write_json(vault/'grid.json',grid)
   # Separate script receives only anonymous timestamps and the fixed grid before any policy/FE joins.
   answer=subprocess.check_output([sys.executable,'-IB',ROOT/'research/blind.py','grid.json','stream.csv','counts.json'],cwd=vault,text=True).strip()
   need(answer==sha(vault/'counts.json'),'blind readback');write_json(vault/'seal.json',dict(counts_sha256=answer,sealed_ns=time.time_ns()))
 write_json(stage/'exports.json',dict(mode=mode,tables=items,policies=d['roles'],elapsed_s=time.monotonic()-start))
def matches_name(items,name):return next(x['file'] for x in items if x['name']==name)
if __name__=='__main__':main()
