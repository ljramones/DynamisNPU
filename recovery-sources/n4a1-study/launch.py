#!/usr/bin/python3 -I
"""Guarded local N3 booking, P2 supervision and independent closure readback."""
import datetime as dt, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parent
OPS=ROOT/'ops/n3'
sys.path.insert(0,str(OPS))
from guards import sha,need,writable,write_json
N1=Path.home()/'DynamisNPU-N1'
LAB=N1/'n4a1-20261226'
REGISTER=Path.home()/'Dynamis/AI-extra/split-work/benchmark-reservations'
BOOK=Path.home()/'DynamisNPU-N0-Review/PF-C-lab/tools/pfc_book.py'
GATE=N1/'tools/gate.sh'
PY='/usr/bin/python3'
FREEZE='131c4851ef2a45cd144bd3e0cde42b2e2bfa6c2cec7867e06cfe4d5fb705432d'
def run(args,**kw):
    return subprocess.run(list(map(str,args)),check=True,**kw)
def verify():
    f=ROOT/'freeze.json';need(sha(f)==FREEZE,'freeze identity')
    m=json.loads(f.read_text())
    for p,want in m['tools'].items(): need(sha(p)==want,'tool identity '+p)
    for key in ['jar','library']:
        need(sha(m['jar_path' if key=='jar' else 'lib_path'])==m[key],'qualification binary '+key)
    need(sha(m['review_path'])==m['zip_sha256'],'N4a ZIP')
    need(sha(ROOT/'inventory.json')==m['inventory'],'test inventory')
    return m
def build_config(m,attempt,meta,run_dir,clone,dest):
    unmodified=attempt/(dest.name+'.base')
    run([PY,'-IB',OPS/'n2_p2_config.py','live','--booking-meta',meta,'--clone',clone,'--head',m['head'],'--tree',m['tree'],
         '--inventory',ROOT/'inventory.json','--header-functions',m['header_path'],
         '--runs-dir',run_dir,'--out',unmodified,'--l1-timeout','180','--l2-timeout','90','--l3-timeout','90'])
    cfg=json.loads(unmodified.read_text()); cfg['notify_cmd']=None
    cfg['steps']=[]
    for mode in m['recordings']:
        earlier=list(LAB.glob('attempts/*/runs/n4a1p2-*/'+mode+'/research-seal.json'))+list(LAB.glob('recovered/*/'+mode+'/research-seal.json'))
        if earlier:
            need(len(earlier)==1,'ambiguous prior seal')
            read=json.loads(earlier[0].read_bytes())
            for name,want in read.items():need(sha(earlier[0].parent/name)==want,'prior seal '+name)
            continue
        folder='{'+mode+'_dir}'
        cfg['steps'].append(dict(name=mode,argv=[PY,'-IB',str(ROOT/'research/acquire.py'),folder,mode],
            cwd=str(attempt),env={},timeout_s=485,validate=dict(argv=[PY,'-IB',str(ROOT/'research/verify_stage.py'),folder,mode],timeout_s=65)))
    need(cfg['steps'],'no remaining recording')
    cfg['independent_status']=str(LAB/'status.jsonl')
    cfg['identities'].update({str(p):dict(path=str(p),sha256=w) for p,w in m['tools'].items()})
    cfg['identities']['n4a-freeze']=dict(path=str(ROOT/'freeze.json'),sha256=FREEZE)
    total=sum(s['timeout_s']+s['validate']['timeout_s'] for s in cfg['steps'])
    booking=cfg['booking'];length=booking['end_epoch']-booking['start_epoch']
    reserve=cfg['limits']['restore_reserve_s']
    cfg['budget']=dict(steps_and_validators_s=total,restore_reserve_s=reserve,needed_at_entry_s=total+reserve,booking_s=length,slack_s=length-total-reserve)
    need(cfg['budget']['slack_s']>=30,'booking margin')
    # All participants get private scratch. No vendor cache deletion or repair.
    for stage in cfg['steps']:
        stage['env'].update(TMPDIR=str(attempt/'tmp')+'/',CFFIXED_USER_HOME=str(attempt/'private-user'),XDG_CACHE_HOME=str(attempt/'private-user/cache'))
    write_json(dest,cfg)
    check=json.loads(dest.read_text())
    need(check['lock_expected_ino']==204330753 and check['lock_path']=='/tmp/dynamis-gpu-benchmark.lock' and
         all(s['name'] in m['recordings'] for s in check['steps']) and check['booking']['id']==json.loads(meta.read_text())['id'],'config readback')
    return check
def drive():
    os.umask(0o077)
    need(sys.argv[1:] in (['--check'],['--run']), 'use --check or --run')
    meta=verify()
    if sys.argv[1]=='--check': print('verified freeze, build, inventory and controls');return 0
    gate=run([GATE,'n4a1-prebook'],capture_output=True,text=True)
    need(json.loads(gate.stdout)['verdict']=='CLEAR','host gate')
    run([OPS/'health'])
    manager=run(['/bin/launchctl','managername'],capture_output=True,text=True)
    need(manager.stdout.strip()=='Aqua','P2 needs foreground Aqua session')
    prior=sorted(REGISTER.glob('N4a1-*.txt'))
    need(len(prior)<3 and all('| CLOSED |' in x.read_text() for x in prior),'attempt limit or open predecessor')
    need(not any('| CLOSED | SUCCESS' in x.read_text() for x in prior),'N4a already qualified')
    idx=len(prior)+1
    attempts=LAB/'attempts';attempts.mkdir(exist_ok=True)
    work=attempts/('prepare-'+str(time.time_ns()));work.mkdir();run_dir=work/'runs'
    for d in [run_dir,work/'logs',work/'tmp',work/'private-user',work/'evidence',work/'recovery']:
        d.mkdir();writable(d)
    for d in [work,attempts,N1/'notices']:writable(d)
    (work/'gate.json').write_text(gate.stdout)
    clone=work/'candidate'
    run(['git','clone','--no-local','-q',meta['repo'],clone]);run(['git','-C',clone,'remote','set-url','--push','origin','DISABLED'])
    run(['git','-C',clone,'update-ref','refs/rollback/accepted-n3','f9e423f11aca30efe8aa1a722cc9e2df8a709e36'])
    need(run(['git','-C',clone,'rev-parse','HEAD'],capture_output=True,text=True).stdout.strip()==meta['head'],'candidate checkout')
    shutil.copy(ROOT/'freeze.json',work/'evidence/freeze.json')
    # Save a recoverable independent copy of the frozen private tooling and lineage before booking.
    shutil.copytree(OPS,work/'recovery/tools',ignore=shutil.ignore_patterns('__pycache__'))
    run(['git','-C',clone,'bundle','create',work/'recovery/candidate.bundle','--all'])
    start=dt.datetime.now(ZoneInfo('America/Toronto')).replace(second=0,microsecond=0)+dt.timedelta(minutes=1)
    spent=0
    for entry in prior:
        data=[json.loads(p.read_text()) for p in LAB.glob('attempts/*/booking.json')]
        info=next((d for d in data if d['id']==entry.stem),None)
        need(info is not None,'missing prior booking metadata')
        spent+=max(0,entry.stat().st_mtime-info['start_epoch'])
    minutes=min(59,int((3600-spent)//60)); bid=start.strftime('N4a1-%Y%m%dT%H%M-0500')+'-a'+str(idx);rid='n4a1p2-'+bid[5:]
    booking=['--register',REGISTER,'--id',bid,'--owner','DynamisNPU N4a1 A-E attribution study (P2)','--start',start.strftime('%Y-%m-%d %H:%M'),'--minutes',str(minutes)]
    # Test the actual generated config on a private stand-in register before creating the live reservation.
    fake=work/'private-register';fake.mkdir()
    fake_args=list(booking);fake_args[1]=fake
    run([PY,'-I',BOOK,'book',*fake_args,'--meta-out',work/'dry-meta.json'])
    build_config(meta,work,work/'dry-meta.json',run_dir,clone,work/'dry-config.json')
    run([GATE,'n4a1-immediate-prebook'])
    import plistlib, re
    scheduled=[]
    for plist in (Path.home()/'Library/LaunchAgents').glob('*.plist'):
        d=plistlib.loads(plist.read_bytes())
        if ('StartCalendarInterval' in d or 'StartInterval' in d) and re.search(r'spa[-_.]?1|benchmark|dynamisnpu|scored|overnight',str(d.get('ProgramArguments',[])),re.I):
            scheduled.append(plist.name)
    need(not scheduled,'potential scheduled protected launcher: '+str(scheduled))
    with (work/'scheduled-launchers.private.txt').open('x') as stream:
        run(['/bin/launchctl','list'],stdout=stream)
    run([PY,'-I',ROOT/'status.py','prebook',f'{bid} planned from {start} for {minutes} minutes; CI and SPA contacts notified'])
    run([PY,'-I',BOOK,'book',*booking,'--meta-out',work/'booking.json'])
    print('RESERVED',bid,'start',start,'minutes',minutes,'work',work,flush=True)
    supervisor=None
    try:
        b=json.loads((work/'booking.json').read_text()); need(b['readback_matches'] and Path(b['file']).read_text().strip()==b['readback'].strip(),'booking readback')
        cfg=build_config(meta,work,work/'booking.json',run_dir,clone,work/'config.json')
        cfg_file=work/'config.json'
        (work/'config.sha256').write_text(sha(cfg_file)+'\n')
        verify()
        with (work/'logs/supervision.log').open('x') as log:
            supervisor=subprocess.Popen([PY,'-I',str(OPS/'n2_p2_supervisor.py'),'--config',str(cfg_file),'--run-id',rid],
                stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
            print('ARMED supervisor pid',supervisor.pid,'run',rid,flush=True)
            write_json(work/'launcher.json',dict(run=rid,booking=bid,supervisor=supervisor.pid,config=sha(cfg_file)))
            rc=supervisor.wait()
        print('SUPERVISOR EXIT',rc,'register:',Path(b['file']).read_text().splitlines()[-1],flush=True)
        return rc
    except BaseException:
        if supervisor is None:
            run([PY,'-I',BOOK,'close','--register',REGISTER,'--id',bid,'--status','INCOMPLETE'])
        raise
if __name__=='__main__': sys.exit(drive())
