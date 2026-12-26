from pathlib import Path
import hashlib,json,os,shutil,tempfile,subprocess,zipfile
os.umask(0o077)
root=Path(__file__).resolve().parent
n1=Path.home()/'DynamisNPU-N1';lab=n1/'n3-takeover-20261226';v=root/'delivery-v1'
review=n1/'review-n3';review.mkdir(mode=0o700,exist_ok=True)
final=review/'20261226-v1-f9e423f11aca'
if final.exists(): raise SystemExit('version exists')
staging=Path(tempfile.mkdtemp(dir=review,prefix='.n3-verify-'))
for p in [v/'content/00-Assessment.md',v/'clean-extraction.json',*v.glob('*.zip'),*v.glob('*.sha256')]:
 shutil.copy2(p,staging/p.name)
archive=next(staging.glob('*.zip'))
digest=hashlib.sha256(archive.read_bytes()).hexdigest()
assert next(staging.glob('*.sha256')).read_text().split()==[digest,archive.name]
receipt=json.loads((staging/'clean-extraction.json').read_text());assert receipt['sha256']==digest
with tempfile.TemporaryDirectory(dir=staging) as tmp:
 with zipfile.ZipFile(archive) as z: z.extractall(tmp)
 checked=json.loads(subprocess.check_output(['/usr/bin/python3','-IB',str(Path(tmp)/'verify.py'),'--base',str(n1/'repo')]))
 assert all(receipt[k]==val for k,val in checked.items())
 assert (Path(tmp)/'00-Assessment.md').read_bytes()==(staging/'00-Assessment.md').read_bytes()
# Retain the exact qualification tooling and compact offline records in the private lab.
e=lab/'offline-and-packaging-v1';e.mkdir(mode=0o700)
for p in [root/n for n in ('ops','revision-one','arena-audit')]:
 shutil.copytree(p,e/p.name,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
for n in ('recover.py','freeze.json','inventory.json','validator-controls.json','pack.py','launch.py','retry-rehearsal.sh','offline-checks.sh','offline-green.sh','rehearse.sh','deliver.py'):
 shutil.copy2(root/n,e/n)
shutil.copy2(v/'content/verify.py',e/'verify.py')
off=root/'offline-iIgp7hvg'
for sub in ('11-green-candidate','15-sanitizers','races','consumer-r1','consumer-n2c'):
 shutil.copytree(off/sub,e/sub,symlinks=True,ignore=shutil.ignore_patterns('caches','modules','swift-build','module-cache','swift-cache','__pycache__'))
for sub in [next(root.glob('rehearsal-*/results')),next(root.glob('retry-rehearsal-*/standins'))]:
 shutil.copytree(sub,e/sub.parent.name,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
for p in off.glob('*.json'):shutil.copy2(p,e/p.name)
for p in off.glob('*.log'):shutil.copy2(p,e/p.name)
for p in [next(root.glob('retry-rehearsal-*/l1.log')),next(root.glob('green-oxRCxNOi/maven.log'))]:shutil.copy2(p,e/(p.parent.name+'-'+p.name))
os.rename(staging,final)
print(final);print(digest)
