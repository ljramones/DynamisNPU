from pathlib import Path
import os, sys, subprocess, json, zipfile, hashlib, shutil, xml.etree.ElementTree as ET
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guards import need,sha,write_json
here=Path(__file__).resolve().parent
def git(p,*args): return subprocess.check_output(['git','-C',p,*args],text=True).strip()
def freeze(root,offline,rehearsal):
    repo=root/'repo'; fixture=repo/'fixtures/tiny-mlp/generated'
    head=git(repo,'rev-parse','HEAD'); tree=git(repo,'rev-parse','HEAD^{tree}')
    need((offline/'PASSED').read_text().splitlines()==[head,tree] and not git(repo,'status','--porcelain'),'clean qualified source')
    results=json.loads((rehearsal/'results/results.json').read_text())
    need(len(results)==73 and all(r['as_expected'] for r in results),'stand-in suite')
    prior=Path.home()/'DynamisNPU-N1/evidence-n2c/18-freeze'
    inv=json.loads((prior/'l1-test-inventory.json').read_text())
    for f in (offline/'11-green-candidate/surefire-reports').glob('TEST-*.xml'):
        xml=ET.parse(f).getroot(); cases=xml.findall('testcase'); need(all(not any(c.find(tag) is not None for tag in ('error','failure','skipped')) for c in cases),'offline test result')
        group='test-hooks' if f.stem.endswith('-test-hooks') else 'default'
        cls=cases[0].get('classname'); names=sorted(c.get('name') for c in cases)
        if cls not in inv[group]: need((cls.endswith('.StatelessPredictionTest') and len(names)==3) or (cls.endswith('.EvidenceReceiptTest') and names==['defaultOmitsFingerprintsAndSeparatesProofFromPrediction']),'unexpected new tests')
        else: need(names==sorted(inv[group][cls]),'missing prior test '+cls)
        inv[group][cls]=names
    write_json(root/'inventory.json',inv)
    target=offline/'clone/target'
    jar=next(target.glob('*.jar'));lib=target/'classes/native/macos-aarch64/libdynamis_npu.dylib'
    with zipfile.ZipFile(jar) as z:
        need(z.read('native/macos-aarch64/build-revision.txt').decode().strip()==head,'jar source identity')
        need(hashlib.sha256(z.read('native/macos-aarch64/libdynamis_npu.dylib')).hexdigest()==sha(lib),'jar native')
        need(not any('TestHooks' in i for i in z.namelist()),'test hook')
    files=sorted(p for d in ['classes','native-tools','test-classes'] for p in (target/d).rglob('*') if p.is_file())+[jar]
    c=json.loads((here/'n04-constants.json').read_text())
    for f,w in c['fixture_files_sha256'].items(): need(sha(fixture/f)==w,f)
    need(sha(here/'historical-swift')==c['binary_sha256'],'historical comparator')
    asset=fixture/'tiny-mlp.aimodel'
    rows=''.join(str(p.relative_to(asset))+'\0'+sha(p)+'\n' for p in sorted(asset.rglob('*')) if p.is_file())
    data=dict(head=head,tree=tree,offline=str(offline),jar=sha(jar),library=sha(lib),asset=hashlib.sha256(rows.encode()).hexdigest(),
              evaluator=sha(here/'n0_evaluate.py'),constants=sha(here/'n04-constants.json'),fixture=c['fixture_files_sha256'],
              aligned=sha(target/'native-tools/npu-native-check'),jdk='/Library/Java/JavaVirtualMachines/temurin-25.jdk/Contents/Home',
              build_files={str(p.relative_to(target)):sha(p) for p in files},
              tools={str(p):sha(p) for p in sorted(here.iterdir()) if p.is_file()},
              inventory=sha(root/'inventory.json'),header=sha(target/'native-tools/header-functions.txt'))
    need(data['evaluator']=='97bc0fc9462794096dee7891ad2448da7b2b7f87e86e11465ab8299f34fea3ad' and
         data['constants']=='62c6dd8e573bcf2e3597fed54fc641d11b9f590d4c28d2ea9cb6533136c13c84','historical evaluation identity')
    write_json(root/'freeze.json',data)
if __name__=='__main__': freeze(*map(Path,sys.argv[1:]))
