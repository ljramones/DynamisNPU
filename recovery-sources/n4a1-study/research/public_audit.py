import csv,hashlib,json,zipfile,xml.etree.ElementTree as E
from pathlib import Path
root=Path(__file__).resolve().parents[1];dest=root/'public';dest.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
sdk=Path('/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk')
files=sorted((sdk/'System/Library/SubFrameworks').glob('CoreAI*.framework/Modules/*.swiftmodule/arm64e-apple-macos.swiftinterface'))
files+=[sdk/'System/Library/Frameworks/CoreAI.framework/Modules/CoreAI.swiftmodule/arm64e-apple-macos.swiftinterface',sdk/'usr/include/os/signpost.h',sdk/'usr/include/os/log.h']
rows=[];index=[]
for p in files:
 index.append(dict(public_sdk_member=str(p.relative_to(sdk)),sha256=sha(p)))
 for n,line in enumerate(p.read_text().splitlines(),1):
  if any(t in line.lower() for t in ['computeunitkind','executionplan','physicaldevice','preferredcompute','allowedcompute','os_signpost_event_emit','os_log_category_points_of_interest']):
   rows.append([p.name if p.suffix!='.swiftinterface' else p.parent.name,n,line.strip()[:300]])
(dest/'sdk-hashes.json').write_text(json.dumps(index,indent=1));(dest/'declarations.json').write_text(json.dumps(rows,indent=1))
baseline=next((Path.home()/'DynamisNPU-N1/review-n4a/20261226-v1-85032b1a4382').glob('*.zip'))
with zipfile.ZipFile(baseline) as z:
 for f in ['tools/evidence.py','tools/controls.py','provenance/installed-templates.txt','provenance/installed-instruments.txt','contract/prediction.schema.json','contract/contract.md','contract/expected-controls.json']:
  (dest/Path(f).name).write_bytes(z.read(f))
p=next((Path.home()/'DynamisNPU-N1/n4a-20261226/attempts').glob('*/runs/n4ap2-*/BlockBA/summary.json'))
(d:=dest/'table-fields.json').write_text(json.dumps(json.loads(p.read_bytes())['table_inventory'],indent=1))
