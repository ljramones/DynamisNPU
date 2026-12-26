from pathlib import Path
import json, tempfile, shutil, sys, copy
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guards import *
from validate import validate_call,compare
from n0_evaluate import evaluate_process, load_constants
here=Path(__file__).resolve().parent
root=Path(sys.argv[1]); f=json.loads((root/'freeze.json').read_text())
out=Path(tempfile.mkdtemp(dir=root,prefix='validator-controls-')); controls=[]
def rejects(name,fn):
    try: fn()
    except (ValueError, OSError, KeyError) as e: controls.append([name,'rejected',str(e)]);return
    raise AssertionError('fault passed '+name)
writable(out);rejects('missing log directory',lambda:writable(out/'missing'))
block=out/'file-as-parent';block.write_text('fixture')
rejects('invalid recovery directory',lambda:writable(block))
c,ch=load_constants(str(here/'n04-constants.json'))
historic=root/'repo/evidence/n0/2026-12-24-cpu-control/native'
test=out/'raw';shutil.copytree(historic,test)
def evaluate():
    e=evaluate_process(c,ch,str(root/'repo/fixtures/tiny-mlp/generated'),'A',str(test),'archived-control',0)
    need(e['verdict']=='pass',str(e['caught_by']))
evaluate();controls.append(['authentic comparator report','pass'])
y=test/'y.bin';raw=y.read_bytes();y.write_bytes(raw[:-1]);rejects('truncated scores',evaluate);y.write_bytes(raw)
t=test/'top.bin';t.write_bytes(bytes(t.stat().st_size));rejects('wrong winners',evaluate)
need(compare([1.,2.],[1.,3.])['first_difference']==1,'first difference')
rejects('nonfinite',lambda:compare([float('nan')],[1.0]))
# The complete public receipt emitted by the offline synthetic transport uses the same serializer.
report=next((Path(f['offline'])/'clone/target/n2-evidence').glob('n3-synthetic-receipt.json'),None)
# Exercise status, descriptors and counter validator independently with controlled matching fields.
p={'candidate':f['head'],'jar_sha256':f['jar'],'bridge_sha256':f['library'],'bridge_abi':2,'artifact_sha256':f['asset'],'function':'main',
   'placement':{'requested_policy':'cpu-only','observed_placement':'unknown','fallback_permitted':False,'specialization_source':'cache','enforced_restriction':'cpu-only'},
   'stage':'complete','status':'OK','inputs':{'x':dict(shape=[1,16,64],dtype='FLOAT32',bytes=4096,sha256='x')},
   'outputs':{n:dict(dtype=d,shape=s,bytes=b,sha256=n) for n,d,s,b in [('top','INT32',[1,16,1],64),('y','FLOAT32',[1,16,32],2048)]}}
d=dict(attempts=3,completed=3,javaBytesCopied=6208,bridgeBytesCopied=6208,heapBytesAllocated=2112)
p.update(transfers_before={k:0 for k in d},transfers_delta=d,transfers_after=dict(d))
def call(data): validate_call(data,f,'cpu-only',{'top':'top','y':'y'},'OK','x')
call(p)
for key, value in [('jar_sha256','wrong'),('transfers_delta',{**d,'completed':2}),('outputs',{})]:
    fault={**p,key:value};rejects('receipt fault '+key,lambda:call(fault))
write_json(root/'validator-controls.json',controls)
