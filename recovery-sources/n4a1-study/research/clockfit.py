import math,statistics
def fit(samples):
    """Unity scale. Even samples calibrate; odd samples and edge bounds validate."""
    if len(samples)!=36 or sorted(x['id'] for x in samples)!=list(range(36)):
        return dict(valid=False,reason='missing or ambiguous signpost',n=len(samples))
    data=[]
    for s in samples:
        a,b,t=s['a'],s['b'],s['trace']
        if b<a:return dict(valid=False,reason='inverted marker bracket',n=len(samples))
        data.append((s['id'],(a+b)//2,t-(a+b)//2,(b-a+1)//2))
    cal=[v for v in data if v[0]%2==0];held=[v for v in data if v[0]%2==1]
    offset=int(statistics.median(v[2] for v in cal))
    span=max(abs(v[1]-w[1]) for v in held for w in cal)
    drift=math.ceil(span*2e-6)
    bound=max(abs(v[2]-offset)+v[3] for v in cal)+1000+drift
    residuals=[v[2]-offset for v in held];violations=sum(abs(v[2]-offset)+v[3]>bound for v in held)
    return dict(valid=violations==0 and bound<=160000,n=36,offset_ns=offset,bound_ns=bound,drift_allowance_ns=drift,
      residuals_ns=residuals,violations=violations,calibration_halfwidth_ns=[v[3] for v in cal],held_halfwidth_ns=[v[3] for v in held],
      signed_calibration_residual_ns=[v[2]-offset for v in cal],reason='held-out test plus 160 us maximum')
