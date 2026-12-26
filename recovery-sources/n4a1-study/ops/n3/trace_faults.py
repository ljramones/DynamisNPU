import os,sys,tempfile,json,contextlib
from pathlib import Path
from unittest.mock import patch,MagicMock
sys.path.insert(0,str(Path(__file__).resolve().parent))
import block
def exercise(root,mode):
    stage=Path(tempfile.mkdtemp(dir=root))
    cfg=stage/'freeze.json';jar=stage/'jar';lib=stage/'lib';jar.touch();lib.touch()
    cfg.write_text(json.dumps(dict(jar=block.sha(jar),library=block.sha(lib),jdk='/unused')))
    p=MagicMock();p.pid=99999;p.poll.side_effect=[None,None,None,None,None] if mode!='denied' else [None]
    p.wait.return_value=1 if mode=='save-failure' else 0
    if mode=='stalled-save':
        p.wait.side_effect=[block.subprocess.TimeoutExpired('synthetic',1),0]
    notifier=MagicMock();notifier.wait.return_value=None if mode=='denied' else 7
    classes=[];ticks=iter([0,1,2,3,4,184])
    def run(argv,*a,**kw):
        if 'PlacementConsumer' in argv:classes.append(str(argv[-2]))
    try:
        with patch.dict(os.environ,{'N4aP2_TOKEN':'synthetic'}),patch.object(sys,'argv',['proof',str(cfg),str(jar),str(lib),str(stage),str(stage),'AB']),patch.object(block,'Notifier',return_value=notifier),patch.object(block,'run',side_effect=run),patch.object(block.subprocess,'Popen',return_value=p),patch.object(block.time,'monotonic',side_effect=lambda:next(ticks)),patch.object(block.time,'sleep'):
            block.main()
    except (ValueError,block.subprocess.TimeoutExpired) as exc:
        assert notifier.cancel.called
        if mode=='denied':assert not classes
        else:assert len(classes)==2
        return dict(mode=mode,blocked=True,reason=str(exc),real_submissions=0)
    raise AssertionError('unexpected trace admission')
if __name__=='__main__':
    print(json.dumps([exercise(sys.argv[1],m) for m in ['denied','stalled-save','save-failure']],indent=1))
