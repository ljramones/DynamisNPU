"""Read only a two-column ANE stream and an independent unlabeled grid. No model metadata."""
import bisect,csv,hashlib,json,sys
from pathlib import Path
def extract(grid,events):
    starts=sorted(int(row[0]) for row in events)
    def count(a,b):return bisect.bisect_left(starts,b)-bisect.bisect_left(starts,a)
    return [[{'count':count(a,b),'shifted':count(a+15_000_000_000,b+15_000_000_000)} for a,b in group] for group in grid]
if __name__=='__main__':
    g,e,out=map(Path,sys.argv[1:])
    with e.open() as stream:counts=extract(json.loads(g.read_bytes()),list(csv.reader(stream)))
    doc={'grid_sha256':hashlib.sha256(g.read_bytes()).hexdigest(),'stream_sha256':hashlib.sha256(e.read_bytes()).hexdigest(),'counts':counts}
    with out.open('x') as f:json.dump(doc,f,separators=(',',':'))
    print(hashlib.sha256(out.read_bytes()).hexdigest())
