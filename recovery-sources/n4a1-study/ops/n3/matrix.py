"""Run the frozen matrix inside a P2 step. Evidence paths are private to this attempt."""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guards import need,sha,write_json
here=Path(__file__).resolve().parent
def run(args,label,cwd,env,records):
    with (cwd/(label+'.stdout')).open('x') as out,(cwd/(label+'.stderr')).open('x') as err:
        proc=subprocess.Popen(list(map(str,args)),cwd=cwd,env=env,stdout=out,stderr=err)
        row=dict(id=label,pid=proc.pid,start=time.time())
        rc=proc.wait(timeout=120)
        row.update(exit=rc,end=time.time())
        records.append(row)
        print(label,'pid',proc.pid,'exit',rc,flush=True)
        need(rc==0,'failed '+label)
def main():
    freeze=json.loads(Path(sys.argv[1]).read_text())
    jar,lib,out,clone=map(Path,sys.argv[2:6])
    out.mkdir(); fixture=out/'fixture'
    shutil.copytree(clone/'fixtures/tiny-mlp/generated',fixture)
    for n,w in freeze['fixture'].items(): need(sha(fixture/n)==w,n)
    need(sha(jar)==freeze['jar'] and sha(lib)==freeze['library'],'L1 artifact identity')
    src=out/'consumer'; src.mkdir()
    shutil.copy(jar,src/'preview.jar')
    shutil.copy(clone/'examples/stateless/Example.java',src/'Example.java')
    shutil.copy(here/'ResourceControl.java',src/'ResourceControl.java')
    aligned=clone/'target/native-tools/npu-native-check'
    need(sha(aligned)==freeze['aligned'],'aligned Swift identity')
    jdk=Path(freeze['jdk']); records=[]
    env={k:v for k,v in os.environ.items() if k in ('USER','HOME','LOGNAME','LANG','N4aP2_TOKEN')}
    temp=out/'private-tmp';temp.mkdir()
    caches=out/'private-user';caches.mkdir()
    env.update(PATH=str(jdk/'bin')+':/usr/bin:/bin',TMPDIR=str(temp)+'/',CFFIXED_USER_HOME=str(caches),XDG_CACHE_HOME=str(caches/'cache'))
    mp=['--module-path','preview.jar','--add-modules','org.dynamisengine.npu']
    java=[jdk/'bin/java','-Xmx128m','-XX:MaxDirectMemorySize=64m','-Djava.io.tmpdir='+str(temp),
          '--enable-native-access=org.dynamisengine.npu',*mp]
    try:
        run([jdk/'bin/javac','--release','25',*mp,'Example.java','ResourceControl.java'],'compile',src,env,records)
        run([*java,'Example','discover'],'discover',src,env,records)
        for arm,policy in [('A','cpu-only'),('B','prefer-neural-engine')]:
            root=out/arm;root.mkdir()
            run([here/'historical-swift','run',fixture,policy,root/'historic'],arm+'-historic',src,env,records)
            for i in range(6):
                run([aligned,'run-aligned',fixture,policy,root/('swift-'+str(i))],arm+'-swift-'+str(i),src,env,records)
            for i in range(3):
                run([*java,'Example',fixture,policy,root/('java-'+str(i)),2],arm+'-java-'+str(i),src,env,records)
        run([*java,'ResourceControl',fixture,temp,here/'footprint'],'resource',src,env,records)
    finally:
        write_json(out/'processes.json',records)
if __name__=='__main__': main()
