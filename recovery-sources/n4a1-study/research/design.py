"""Generate the prospective codes and label-free relative grids before acquisition."""
import json, random, hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
for b,seed in enumerate([819002,743911,502297,398891,917513]):
 name='Proof' if b==0 else 'Code'+str(b)
 rng=random.Random(seed)
 labels=[0,1,3,6]*4;rng.shuffle(labels)
 grid=random.Random(100101+b);ms=0;offset=[]
 for j in range(16):
  offset.append(ms);ms+=grid.randrange(330,481)
 roles=['cpu-only','sham','prefer-neural-engine'] if b in (0,1,4) else ['prefer-neural-engine','sham','cpu-only']
 d=dict(block=name,seed=seed,labels=labels,roles=roles,offsets_ms=offset,window_ms=180,start_s=[28,67,104])
 p=root/'schedules'/(name+'.json');p.parent.mkdir(exist_ok=True);p.write_text(json.dumps(d,sort_keys=True)+'\n')
print('five schedules generated')
