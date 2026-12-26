import sys,random,copy,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from clockfit import fit
from blind import extract
from random_test import test
s=[dict(id=i,a=i*1000000,b=i*1000000+100,trace=900000000+i*1000000+50) for i in range(36)]
assert fit(s)['valid']
def reject(name,fn):
 v=copy.deepcopy(s);fn(v);assert not fit(v)['valid'],name
reject('shift',lambda v:v[5].update(trace=v[5]['trace']+800000))
reject('drift',lambda v:[a.update(trace=a['trace']+a['id']*40000) for a in v])
reject('duplicate',lambda v:v.append(v[0]))
reject('missing',lambda v:v.pop())
assert extract([[[1,5],[7,9]]],[])==[[{'count':0,'shifted':0},{'count':0,'shifted':0}]]
assert extract([[[1,5],[7,9]]],[(1,2),(4,6),(5,7),(15000000001,15000000003)])[0][0]==dict(count=2,shifted=1)
x=[0,1,3,6]*4
t=test([dict(labels=x,block=str(i),seed=i,preferred=x,cpu=[0]*16,sham=[0]*16,shifted=[0]*16,eligible=True) for i in range(4)])
assert t['decision']=='replicated temporal code association'
print(json.dumps(dict(clock=['valid','held-out shift refused','drift refused','duplicate refused','missing observer refused'],
    blinded=['empty','contaminated','fixed half-open edges','shifted'],synthetic_randomization=t['one_sided_p'])))
