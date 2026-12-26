import json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'public'))
from controls import cases
from evidence import classify,decode,sha
raw,e,results=cases()
def join(target_run,observation,receipts,r):
 if target_run!=observation['run'] or observation['seal']!=sha(raw):return 'quarantine-trace'
 return classify(r,receipts,observation['data'])['evidence']
assert join('A',{'run':'B','seal':sha(raw),'data':e},[raw],raw)=='quarantine-trace'
assert join('A',{'run':'A','seal':'wrong','data':e},[raw],raw)=='quarantine-trace'
results['different recording']='quarantine-trace';results['wrong export seal']='quarantine-trace'
print(json.dumps(results,indent=1))
