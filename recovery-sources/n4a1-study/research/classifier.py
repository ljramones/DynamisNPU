"""Temporal descriptions for anonymized intervals and independent Function Execute windows."""
import math,statistics
def quant(a):
 if not a:return None
 s=sorted(a)
 def q(p):
  k=(len(s)-1)*p;i=int(k);return s[i]+(s[min(i+1,len(s)-1)]-s[i])*(k-i)
 return dict(n=len(s),min=s[0],p05=q(.05),p25=q(.25),p50=q(.5),p75=q(.75),p95=q(.95),max=s[-1])
def hit(a,b,s,e):return a<e and s<b
def analyze(pred,calls,idles,phases,shifted):
 groups={};wins=[(c[2],c[3],c[0],c[1]) for c in calls];cont=over=0;unique=set();classified={}
 flags={'short_inside':0,'long_inside':0,'short_outside':0,'long_outside':0};bad=[]
 for j,(a,b) in enumerate(pred):
  inside=[w for w in wins if hit(a,b,*w[:2])]
  cls=next((tag for s,e,tag in phases if hit(a,b,s,e)),'outside')
  if inside:cls='FE/'+inside[0][2];unique.add(j)
  elif any(hit(a,b,s,e) for s,e in idles):cls='idle'
  elif any(hit(a,b,s,e) for s,e in shifted):cls='shifted'
  over+=len(inside);cont+=sum(s<=a and b<=e for s,e,*_ in inside)
  d=(b-a)/1000;groups.setdefault(cls,[]).append((a,b,d))
  tag=('short' if 0<d<=10 else 'long')+('_inside' if inside else '_outside')
  flags[tag]+=1
  if tag in ('short_outside','long_inside') and len(bad)<12:bad.append(dict(index=j,region=cls,duration_us=d))
 for k,v in groups.items():
  v.sort();classified[k]=dict(duration_us=quant([x[2] for x in v]),gap_us=quant([(v[i][0]-v[i-1][1])/1000 for i in range(1,len(v))]))
 by_policy={}
 for p in sorted({c[0] for c in calls}):
  wc=[c for c in calls if c[0]==p]
  counts=[sum(c[2]<=a and b<=c[3] for a,b in pred) for c in wc]
  by_policy[p]=dict(calls=len(wc),calls_with_containment=sum(n>0 for n in counts),miss_indices=[c[1] for c,n in zip(wc,counts) if not n])
 return dict(events=len(pred),overlap_pairs=over,contained_pairs=cont,distinct_overlapping=len(unique),unmatched=len(pred)-len(unique),by_policy=by_policy,
    counts=flags,classes=classified,counterexamples=bad,idle_hits=[sum(hit(a,b,s,e) for a,b in pred) for s,e in idles],
    shifted_hits=[sum(hit(a,b,s,e) for a,b in pred) for s,e in shifted])
