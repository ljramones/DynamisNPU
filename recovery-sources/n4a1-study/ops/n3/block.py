"""Single protected N4a acquisition, bounded recorder/save/export, no retries."""
from pathlib import Path
import datetime as dt, json, os, shutil, subprocess, sys, time, uuid
import xml.etree.ElementTree as ET
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guards import sha, need, write_json
from notify_start import Notifier
HERE=Path(__file__).resolve().parent
F=Path.home()/'DynamisNPU-N0-Review/N0.4-R2B-1/lab/fixtures/R2B-6'
SCHEMAS=['ane-hw-intervals','os-signpost','metal-gpu-intervals','mps-hw-intervals','time-profile']

def run(argv,timeout,env=None):
    subprocess.run(list(map(str,argv)),check=True,timeout=timeout,env=env)

def export(trace, out, xpath, dest, env):
    cmd=['/usr/bin/xcrun','xctrace','export',trace]
    run(cmd+(['--toc'] if xpath is None else ['--xpath',xpath])+['--output',out/dest],90,env)
    need((out/dest).stat().st_size>0,'empty export '+dest)

def main():
    freeze, jar, lib, clone, stage, mode=sys.argv[1:]
    config=json.loads(Path(freeze).read_text())
    stage=Path(stage); clone=Path(clone); jar=Path(jar); lib=Path(lib)
    need(os.environ.get('N4aP2_TOKEN'),'requires active N4a P2 driver token')
    need(sha(jar)==config['jar'] and sha(lib)==config['library'],'production identity')
    fixture=json.loads((F/'fixture.json').read_text())
    for kind,root in [('asset_files_sha256',F/fixture['asset']),('vector_files_sha256',F)]:
        for filename,digest in fixture[kind].items(): need(sha(root/filename)==digest,'fixture identity '+filename)
    need(sha(F/'fixture.json')==json.loads((HERE/'r2b-numeric-budgets.json').read_text())['variants']['R2B-6']['fixture_json_sha256'],'fixture manifest')
    need(shutil.disk_usage(stage).free>30_000_000_000,'disk reserve')
    jdk=Path(config['jdk'])/'bin'
    module=['--module-path',jar,'--add-modules','org.dynamisengine.npu']
    run([jdk/'javac','--release','25',*module,'-d',stage,clone/'examples/placement/PlacementConsumer.java'],25)
    trace=stage/'capture.trace'
    key='org.dynamis.n4a.'+uuid.uuid4().hex
    listener=Notifier(key)
    env=dict(os.environ)
    # Instruments uses its normal per-user configuration as in R2C. Java retains isolated caches.
    for k in ['CFFIXED_USER_HOME','XDG_CACHE_HOME']: env.pop(k,None)
    log=(stage/'recorder.private.log').open('xb')
    start=time.monotonic()
    p=subprocess.Popen(['/usr/bin/xcrun','xctrace','record','--template','Core AI','--all-processes',
         '--time-limit','180s','--output',str(trace),'--notify-tracing-started',key],stdout=log,stderr=subprocess.STDOUT,env=env)
    try:
        need(listener.wait(33) is not None and p.poll() is None,'recorder did not acknowledge recording start')
        t0=time.monotonic()
        write_json(stage/'started.json',dict(recorder_pid=p.pid,utc=dt.datetime.now(dt.timezone.utc).isoformat(),
            start_latency_s=t0-start,mode=mode))
        jobs={'rehearsal':['explicit-alternative','default'],'AB':['cpu-only','prefer-neural-engine'],
              'BA':['prefer-neural-engine','cpu-only']}[mode]
        for index,policy in enumerate(jobs):
            target=t0+[22,88][index]
            time.sleep(max(0,target-time.monotonic()))
            need(p.poll() is None,'premature recorder exit')
            run([jdk/'java','-Xmx160m','--enable-native-access=org.dynamisengine.npu',*module,'-cp',stage,
                 'PlacementConsumer',F,policy,stage/policy],50)
        need(p.wait(timeout=max(1,t0+360-time.monotonic()))==0,'unclean recorder save')
        need(time.monotonic()-t0>=175,'short recording')
    finally:
        listener.cancel()
        if p.poll() is None:
            p.terminate()
            try:p.wait(timeout=12)
            except subprocess.TimeoutExpired:p.kill();p.wait()
        log.close()
    out=stage/'exports';out.mkdir()
    export(trace,out,None,'toc.xml',env)
    run1=ET.parse(out/'toc.xml').getroot().find("run[@number='1']")
    need(run1 is not None and run1.findtext('info/summary/end-reason')=='Time limit reached','incomplete recording')
    export(trace,out,'/trace-toc/run[@number="1"]/processes','processes.xml',env)
    tables=run1.findall('data/table')
    rows=[]
    for name in SCHEMAS:
        matches=[(i,t) for i,t in enumerate(tables,1) if t.get('schema')==name and
                 (name!='os-signpost' or (t.get('category')=='DefaultProfiler' and 'com.apple.coreai' in t.get('subsystem','')))]
        need(matches,'critical table missing: '+name)
        for i,t in matches:
            dest=name+'-'+str(i)+'.xml'
            export(trace,out,'/trace-toc/run[@number="1"]/data/table[%d]'%i,dest,env)
            rows.append(dict(name=name,file=dest,sha256=sha(out/dest)))
    write_json(stage/'exports.json',dict(mode=mode,tables=rows,policies=jobs,elapsed_s=time.monotonic()-start))
if __name__=='__main__':main()
