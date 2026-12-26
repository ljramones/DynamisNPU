"""Install the frozen clean build in a pristine checkout and run all N2 live checks."""
from pathlib import Path
import json, os, shutil, subprocess, sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guards import need,sha
freeze=json.loads(Path(sys.argv[1]).read_text())
source=Path(freeze['offline'])/'clone/target'
target=Path.cwd()/'target'
target.mkdir(mode=0o700)
for name,want in freeze['build_files'].items():
    src=source/name; dst=target/name
    need(sha(src)==want,'frozen build changed '+name)
    dst.parent.mkdir(exist_ok=True,parents=True)
    shutil.copy(src,dst)
    need(sha(dst)==want,'staged bytes '+name)
(target/'native-reports').mkdir()
args=['/opt/homebrew/bin/mvn','-o','-B','-Dmaven.repo.local='+str(Path(os.environ['HOME'])/'.m2/repository'),'-Ddynamisnpu.model-calls=true','-Ddynamisnpu.neural-engine=false',
      '-Ddynamisnpu.bridge.expected=true','-DskipTests=false','surefire:test@default-test','surefire:test@test-hooks',
      'surefire:test@test-hooks-model-call','exec:exec@native-bridge-selftest','exec:exec@native-lifecycle-check',
      'exec:exec@native-abi-check-offline','exec:exec@native-abi-check']
if sys.argv[2:] == ['--rehearse-offline']:
    args[args.index('-Ddynamisnpu.model-calls=true')]='-Ddynamisnpu.model-calls=false'
    args.remove('surefire:test@test-hooks-model-call')
    args.remove('exec:exec@native-abi-check')
elif len(sys.argv)!=2:
    raise ValueError('unknown mode')
sys.exit(subprocess.run(args).returncode)
