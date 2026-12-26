"""One predeclared confirmatory test; shuffled labels preserve arm pairing and each block's multiset."""
import math,random,statistics,itertools
def corr(x,y):
    a=[v-statistics.mean(x) for v in x];b=[v-statistics.mean(y) for v in y]
    den=math.sqrt(sum(v*v for v in a)*sum(v*v for v in b))
    return sum(i*j for i,j in zip(a,b))/den if den else 0.0
def fast(x,y):
    m=sum(x)/len(x);n=sum(y)/len(y)
    d=math.sqrt(sum((a-m)**2 for a in x)*sum((a-n)**2 for a in y))
    return [(v-n)/d if d else 0.0 for v in y]
def test(blocks,draws=12000):
    effects=[];units=[];rng=random.Random(457163)
    for d in blocks:
        x=d['labels']; eff=corr(x,d['preferred']);controls={k:corr(x,d[k]) for k in ['cpu','sham','shifted']}
        dec=x.copy();random.Random(26691+d['seed']).shuffle(dec)
        effects.append(dict(block=d['block'],preferred=eff,**controls,decoy=corr(dec,d['preferred']),
           false_matches=sum(1 for a,b in zip(x,d['preferred']) if a==0 and b>0),
           missed_nonempty=sum(1 for a,b in zip(x,d['preferred']) if a>0 and b==0),
           eligible=d['eligible']))
        if d['eligible']:units.append((x,fast(x,d['preferred']),eff))
    if not units:return dict(per_recording=effects,valid_blocks=0,decision='exploratory')
    observed=statistics.mean(v[2] for v in units);ge=0
    for _ in range(draws):
        val=0.
        for x,b,_ in units:
            perm=x.copy();rng.shuffle(perm);val+=sum(i*j for i,j in zip(perm,b))
        ge+=val/len(units)>=observed-1e-12
    p=(ge+1)/(draws+1)
    boot=sorted(sum(t)/len(units) for t in itertools.product([u[2] for u in units],repeat=len(units)))
    replicated=len(units)==4 and sum(u[2]>=.5 for u in units)>=3 and p<=.01 and all(abs(e['cpu'])<.5 and abs(e['sham'])<.5 for e in effects)
    return dict(per_recording=effects,valid_blocks=len(units),pooled_mean_r=observed,exceedances=ge,draws=draws,one_sided_p=p,
      bootstrap_recording_interval=[boot[int(.025*(len(boot)-1))],boot[math.ceil(.975*(len(boot)-1))]],
      decision='replicated temporal code association' if replicated else 'exploratory or inconclusive')
