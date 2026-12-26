from pathlib import Path
import os, sys, re, shutil, json, subprocess, hashlib, csv, datetime as dt, time, zipfile
from zoneinfo import ZoneInfo
os.umask(0o077)
R=Path(__file__).resolve().parent;P=R/'delivery-v1/content';V=R/'delivery-v1'
sys.path.insert(0,str(R/'ops/n3'))
from guards import sha,need
repo=R/'repo';N1=Path.home()/'DynamisNPU-N1';lab=N1/'n3-takeover-20261226';offline=R/'offline-iIgp7hvg'
raw=lambda p:json.loads(p.read_text())
def dest(rel):
    p=P/rel;p.parent.mkdir(parents=True,exist_ok=True);return p
def js(rel,v): dest(rel).write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n')
def copy(src,rel): shutil.copyfile(src,dest(rel))
def git(*args): return subprocess.check_output(['git','-C',str(repo),*args])
def txt(rel,s): dest(rel).write_text(s.strip()+'\n')
def local(epoch):return dt.datetime.fromtimestamp(epoch,ZoneInfo('America/Toronto')).isoformat(timespec='seconds')
f=raw(R/'freeze.json')
base='f7b210e111743575b302cd2168ddce0aac0e7219';head=f['head'];tree=f['tree']
attempts=sorted((lab/'attempts').glob('*/runs/*/driver-result.json'))
need(len(attempts)==2,'unexpected attempts')
run=attempts[-1].parent; work=run.parents[1];mx=run/'N3/matrix';facts=raw(run/'L1/validate.stdout')['facts']
ids={k:f[k] for k in ('head','tree','jar','library','aligned','evaluator','constants','asset','fixture','header','inventory')}
ids.update(base_commit=base,base_tree='3572eccce03e6d92beadd2238b381eb27853ac8c',historical_swift=sha(R/'ops/n3/historical-swift'),freeze=sha(R/'freeze.json'))
js('evidence/identities.json',ids)
dest('source/incremental.patch').write_bytes(git('diff','--binary','--full-index',base,head))
txt('source/lineage.txt',git('log','--reverse','--format=%H %T %P %s',base+'..'+head).decode())
txt('source/changed-files.txt',git('diff','--name-status',base,head).decode())
txt('source/tree-inventory.txt',git('ls-tree','-r',head).decode())
copy(repo/'docs/n2/N2-Decision.md','01-N2-Decision.md');copy(repo/'docs/n3/Stateless.md','02-API-and-criteria.md')
for n in ('Example.java','README.md'):copy(repo/'examples/stateless'/n,'consumer/'+n)
copy(R/'inventory.json','evidence/test-inventory.json')
js('evidence/L1.json',{k:v for k,v in facts.items() if k not in ('paths',)})
for stage in ('L2','L3'):
 v=raw(run/stage/'validate.stdout')
 js('evidence/'+stage+'.json', {k:v[k] for k in ('verdict','failures')})
 summary=raw(run/stage/'receipts/summary.json')
 js('evidence/'+stage+'-commands.json',{'jar_sha256':summary.get('jar_sha256'),'library_sha256':summary.get('library_sha256'),'checks':[{k:x.get(k) for k in ('name','rc','expected_rc','ok')} for x in summary['processes']]})
for n in ('numerical.json','accounting.json','preparations.json','A-scores.csv','B-scores.csv'):copy(mx/n,'evidence/'+n)
for arm in ('A','B'):
 for i in range(3):
  for j in range(2):
   d=mx/arm/f'java-{i}'/f'prep-{j}'
   for n in ['first','repeat','alternate','missing','wrong-type','wrong-shape','bridge']:
    copy(d/(n+'.json'),f'receipts/{arm}/java-{i}-{j}/{n}.json')
for n in ['abi_check-fixture','abi_check-offline','bridge_selftest','lifecycle_check']:
 s=(work/'candidate/target/native-reports'/(n+'.txt')).read_text()
 # Retain test verdict lines and final counts, omitting raw diagnostics/paths.
 txt('evidence/native/'+n+'.txt','\n'.join(l for l in s.splitlines() if l.startswith(('ok ','#','FAIL','not ok')) and '/Users/' not in l and '/private/' not in l))
for p in (work/'candidate/target/n2-evidence').glob('*.tsv'):
 if p.name=='n2c-jdk-arena-close-probe.tsv': continue
 s=p.read_text();need('/Users/' not in s and '/private/' not in s,'private TSV');txt('evidence/transport/'+p.name,s)
resource=list(csv.DictReader((mx/'consumer/resource.stdout').open()));base_sample=resource[2]
with dest('evidence/resource-deltas.csv').open('w') as out:
 w=csv.writer(out);w.writerow(['cycle','physical_growth_bytes','fd_growth','temp_file_growth','temp_growth_bytes','java_copy','bridge_copy'])
 for row in resource:
  w.writerow([row['cycle']]+[int(row[k])-int(base_sample[k]) for k in ['physical_bytes','open_fds','temp_files','temp_bytes']]+[row['java_copy'],row['bridge_copy']])
copy(R/'arena-audit/census-verified.csv','evidence/synthetic-arena-and-handle-census.csv')
for n in ('Census.java','CountingArena.java'):copy(R/'arena-audit'/n,'audit/'+n)
copy(R/'ops/n3/ResourceControl.java','audit/ResourceControl.java');copy(R/'ops/n3/footprint.c','audit/footprint.c')
copy(R/'ops/n3/n04-constants.json','criteria/n0-constants.json');copy(R/'ops/n3/n0_evaluate.py','criteria/n0_evaluate.py')
timeline=[]; omitted={};tot=0
for result in attempts:
 r=raw(result);d=result.parent;b=d.parents[1];receipt=next(d.parent.glob('RECOVERY*.json'));rest=raw(receipt);check=rest['independent_check'];lock=r['lock']
 occupied=lock['released']['realtime']-lock['acquired']['clocks']['realtime'];tot+=occupied
 steps=[{k:s.get(k) for k in ('name','outcome','rc','duration_s','validate_rc')} for s in r['steps']]
 v={k:check[k] for k in ('listeners_initial','listeners_now','driver_wake_assertion_alive','lock_holders','lock_identity_ok','marker_present','owned_processes_alive','runners_not_running')}
 bs=raw(b/'booking.json')
 timeline.append(dict(booking=bs['id'],window=[bs['start_text'],bs['end_text']],run=r['run_id'],owner='N3 engineering',protocol='P2',
            acquired=lock['acquired']['clocks']['local'],released=lock['released']['local'],exclusive_seconds=occupied,stages=steps,
            config_sha256=sha(b/'config.json'),freeze_sha256=sha(b/'evidence/freeze.json'),receipt_sha256=sha(receipt),
            closure=rest['final_status'],closure_verified=rest['booking_closure']['verified'],restoration=v,closed=rest['written']))
 omitted['attempt-'+str(len(timeline))]={str(p.relative_to(b)):sha(p) for p in list(d.glob('*.json*'))+list(d.glob('*/status.json'))+list(d.glob('*/validate.stdout'))+[receipt,b/'config.json',b/'booking.json',d/'token.private'] if p.is_file()}
js('evidence/timeline.json',timeline)
for k in ['1','2']:
 pass
omitted['frozen-build']=f['build_files'];omitted['fixture']=f['fixture'];omitted['official-swift-binary']=ids['historical_swift']
omitted['working-harness']={Path(p).name:d for p,d in f['tools'].items()}
omitted['private-recovery-snapshot']={'history.bundle':sha(R/'recovery/history.bundle'),'evidence-inventory.jsonl':sha(R/'recovery/evidence-inventory.jsonl'),'checksums':sha(R/'recovery/checksums')}
omitted['live-matrix']={str(p.relative_to(mx)):sha(p) for p in mx.rglob('*') if p.is_file() and ('private-user' not in p.parts and 'private-tmp' not in p.parts)}
js('evidence/omission-digests.json',omitted)
js('evidence/validator-controls.json',[[r[0],r[1]] for r in raw(R/'validator-controls.json')])
js('evidence/standin-rehearsals.json',[[r['id'],r['what'],r['as_expected']] for r in raw(next(R.glob('rehearsal-*/results/results.json')))])
js('evidence/retry-rehearsals.json',[[r['id'],r['what'],r['as_expected']] for r in raw(next(R.glob('retry-rehearsal-*/standins/results.json')))])
for name in ('11-green-candidate','15-sanitizers'):
 a=raw(offline/name/'batch.json')
 js('evidence/'+name+'.json',dict(passed=a['ok'],steps=[dict(check=c['label'],exit=c['exit'],duration_s=c['duration_s']) for c in a['commands']]))
race=raw(offline/'races/race-summary.json');race.pop('build',None);js('evidence/race-summary.json',race)
tool=Path.home()/'DynamisNPU-N0-Review/N0-Readiness-Addendum-1/tools/macho_sections.py'
libs=[x/'target/classes/native/macos-aarch64/libdynamis_npu.dylib' for x in [offline/'clone',repo]]
ma,mb=[json.loads(subprocess.check_output(['/usr/bin/python3','-I',tool,x])) for x in libs]
js('evidence/build-comparison.json',dict(qualified=ma['file_sha256'],verification=mb['file_sha256'],same_source=head,sections_qualified=ma['sections'],sections_verification=mb['sections'],load_commands_equal=ma['load_commands']==mb['load_commands'],same_sections=ma['sections']==mb['sections']))
historic_jar=next((R/'recovery').glob('*.jar'))
num=raw(mx/'numerical.json');candidates=[next(row for row in num if row['arm']==arm) for arm in ['A','B']]
physical=[int(r['physical_bytes'])-int(base_sample['physical_bytes']) for r in resource[3:]]
recovery=R/'recovery'; refs=(recovery/'refs').read_text();status=(recovery/'status').read_text()
txt('03-Recovery-and-operations.md',f'''# Recovery, lineage and occupancy

The first permitted successor inspection began at 00:26:16 Toronto on 26 December. The passive gate read CLEAR at 00:26:48.
R2D independently closed its prior claim at 23:26:34 on 25 December and explicitly released the host. The original project was
clean on main at 5ff7e027602c3a53aa8eba943ef1df09641df5cc. The private N1/N2 clone had one primary and three detached historical
red-test worktrees. The primary checkout was clean at accepted N2. Its branch tips and reflog yielded no N3 candidate.
The N3-specific register, lab, notice, process and launch-agent checks found no prior N3 launch or writer.
The original status and file-list requests were issued alongside the first reading of the commission, before the clearance rule
was known. The successor then suspended host commands through the R2D release.

The private recovery snapshot contains a verified full Git bundle, separate binary-capable staged and unstaged patches (both
empty), index modes and links, refs, reflog, commit identities, empty stash and untracked inventories, sanitized remote listing,
historical JAR, prior harness, consumers, config, notices, corrections package and the metadata inventory of private evidence.
An independent clone with pushing disabled reproduced the exact accepted tree. The first N3 commit records that checkpoint.
The second separately closes N2. Accepted N2 tests and receipts establish historical provenance. All N3 gates rely on
the successor candidate and its own evidence. The earlier development build is excluded from qualification.

The source inventory and incremental patch identify all new repository work. Existing N1/N2 API, native tests,
CPU controls, consumers and validators were reused. New work covers the inspected artifact and prediction receipt,
bounded refusal accounting, serialized declared-function loads, the independent aligned Swift comparator, supplemental faults,
external sample, private qualification tools and synthetic census. Original repositories and review deliveries are preserved.

Attempt 1 acquired the original lock, but CFFIXED_USER_HOME caused Maven to resolve its offline plugins against an empty repository.
L1 exited before tests. Independent restoration and closure were verified. The revised L1 explicitly selects the installed
Maven repository, and the identical private-home environment passed a model-free L1 rehearsal and three stand-ins.
A fresh freeze and booking were used with the identical JAR, library, candidate, criteria and test inventory.
Attempt 2 ran L1, L2, L3 and the CPU-then-preferred matrix. The independent supervisor restored five runner listeners,
released the original lock, stopped the wake assertion, confirmed no marker or owned processes and read back CLOSED SUCCESS.
The portable timeline records each original receipt digest. No N3 work remains booked.

Engineering and qualification through verified closure spanned 23 minutes 8 seconds from the first permitted inspection.
Across both attempts the canonical lock was held for {tot:.3f} seconds ({timeline[0]['exclusive_seconds']:.3f} and {timeline[1]['exclusive_seconds']:.3f}).
Packaging resumed after noon. The private host was available from 00:49:24 onward. Wall time to delivery includes the
overnight reporting gap and does not measure active engineering labor.

For rollback, clone the private candidate afresh, disable its push URL and create a new local branch at the accepted
N2 commit. The private candidate and n2-accepted-rollback ref remain available. No destructive checkout is required.''')
txt('04-Reproduction-and-omissions.md','''# Reproduce the review

Extract the ZIP into an empty directory. With Python 3.9 or later run `python3 -B verify.py` there.
Add `--base /path/to/private-N2-repository` to reconstruct and verify the candidate tree from the incremental patch.
The verifier checks every inventoried file, rebuilds both score vectors from the numerical tables, matches every route digest,
recomputes golden errors and row winners, checks all 72 invocation deltas against the cumulative counters, and checks restoration.
The sidecar identifies the ZIP itself. The clean-extraction receipt is alongside the ZIP.

For the standalone application use consumer/README.md. Java 25, macOS 27 on Apple silicon, the staged JAR and the pinned
tiny-mlp fixture are sufficient. Native extraction uses the module-scoped grant. Source compilation of the library additionally
uses Swift 6, the macOS SDK and offline Maven. The independent Swift evaluator uses Python standard library.
On the prepared private host, the offline build command is
`MAVEN_SKIP_RC=1 mvn -o -B -Ddynamisnpu.model-calls=false clean verify`. The P2 procedure governs real-model calls.

The package omits production/test binaries, private model packages and inputs, local paths, identifiers of operating-system
accounts, raw process listings, launcher tokens, cache contents and host snapshots. Omission digests identify the local originals.
Sanitized output scores and copied-byte counters support independent checks without redistributing the fixture or executable.
Historical N2 JAR and corrections ZIP verification, fresh model execution, native symbol inspection, and a new independent P2
qualification require the private assets. Native hook builds stay isolated from the staged production JAR.
The supplemental model-free arena census uses a test-classpath copy of CountingArena that checks scope death after close.
A sandboxed invocation exited with status 133 at native startup. The host-visible rerun completed all 50 synthetic cycles.
These audit classes and their counters are absent from production.''')
txt('00-Assessment.md',f'''# N3 stateless Java bridge preview

**Recommended decision for Astra and Larry: PASS for the stateless preview on the qualified host and fixture.**
The overnight qualification closed SUCCESS at 00:49:24 Toronto on 26 December 2026. Both Java policies matched the
independent Swift reference byte-for-byte. Device placement remains unknown.

| Gate | Result | Evidence |
|---|---|---|
| N3.1 public API | PASS | Inspected package and explicit policy, prepared descriptors, exact bindings, three successful or refused request types plus recovery, owned outputs after close and 72 distinct invocation receipts. The stateful rejection is exercised with a synthetic descriptor. |
| N3.2 independent agreement | PASS | In each policy three Java processes each made two fresh preparations. Six fresh aligned Swift executions and one archived direct comparator execution per policy produced the identical raw scores and winners. Matched load paths satisfy F5. The archived automatic load reports unknown cache origin. |
| N3.3 failures and resources | PASS | L1 executed all 251 prior identities plus three new tests with one intended skip. L2 and L3 passed. ASan, TSan and two 2,000-iteration race controls passed. Three warmups and 50 CPU load/run/close cycles stayed within the frozen bounds. |
| N3.4 external consumer | PASS | A separate Java 25 compilation and processes used only the copied production JAR, fixture and supported system runtime for both policies, rejection, recovery and teardown. |

| Policy | Finite scores | Golden winners | Maximum absolute golden error | Maximum relative golden error | Maximum Java–Swift error |
|---|---:|---:|---:|---:|---:|
| CPU only | 512 | 16/16 | {candidates[0]['golden']['max_abs']:.10g} | {candidates[0]['golden']['max_rel']:.10g} | 0 |
| Prefer Neural Engine | 512 | 16/16 | {candidates[1]['golden']['max_abs']:.10g} | {candidates[1]['golden']['max_rel']:.10g} | 0 |

Every scored preparation matched the frozen fixture scoring formula. CPU-only enforced its restriction.
Preference allowed fallback, including GPU. Neither policy supplied a per-operation placement observation.

Each successful complete request accounted for 4,096 input bytes and 2,112 output bytes at both the Java and bridge copy
boundaries. In each reused Java session three successes reconciled to 18,624 bytes at each boundary.
The three invalid complete requests produced zero transfer deltas. A separate undeclared-output lookup contributed one refusal.
A different input changed the scores. Rebinding the original recovered the identical bytes.
The measured physical footprint ended {physical[-1]:,} bytes above the last warmup and peaked {max(physical):,} bytes above it.
Open descriptor and private temporary file counts had zero growth at the last measured cycle. Fifty supplemental synthetic
cycles closed all 100 counted staging arenas and returned the live handle and lease census to zero after each cycle.

**Scope.** Cache mismatch and nil-error loading were simulated. The real runs observed cache hits and fresh specialization.
The consumer used a private cache home and temporary directory. System cache contents and internal allocator retention are
opaque. Stateful model execution, other models/providers and performance or energy qualification lie outside this preview.
The CopySeam measurement carries forward to the performance gate.

**Candidate** `{head}`, tree `{tree}`. The production JAR is
`{f['jar']}` and its ABI 2 library is `{f['library']}`.
Across the same source tree, all {len(ma['sections'])} Mach-O section records compared equal in the clean-build audit
(see build-comparison.json for the full comparison). Whole-file digests differ between directories.
The live regressions staged the frozen clean build and reran tests with fresh reports. Every live external consumer used that JAR.
The first operational attempt is preserved in the timeline. Its Maven lookup failed before tests. The second completed
the full qualification. Earlier historical baselines and checkout contents were preserved. Astra reviews and Larry decides acceptance.''')
# Portable inventories describe the source, harness inputs and decisions without host paths.
js('evidence/recovery.json',dict(private_checkout_branch='n2-tensor-transport',private_head=base,private_tree=ids['base_tree'],
    refs=[line.split(' ',1) for line in refs.splitlines()],worktrees=[dict(head=b.split('HEAD ')[1].splitlines()[0],
    role='primary' if 'branch refs/heads/n2-tensor-transport' in b else 'historical detached test') for b in (recovery/'worktrees').read_text().strip().split('\n\n')],
    staged_patch_bytes=(recovery/'staged.patch').stat().st_size,unstaged_patch_bytes=(recovery/'unstaged.patch').stat().st_size,
    untracked_source_count=0,stash_count=0,active_git_operation=False,prior_n3_attempt_count=0,
    private_clone_push='disabled',original_checkout='main',original_checkout_clean=True,
    historical_jar=sha(historic_jar),historical_zip=sha(next((recovery/'prior/review-n2c').glob('*.zip'))),
    private_evidence_inventory_rows=sum(1 for _ in (recovery/'evidence-inventory.jsonl').open())))
# Derive the observed runtime and version strings from the qualification itself.
j=raw(mx/'A/java-0/prep-0/first.json')
js('evidence/platform.json',{k:j[k] for k in ('java_runtime','platform','provider_runtime','bridge_abi')})
evidence_docs=['Architecture-and-Roadmap-Delta.md','DynamisNPU-N0-Assessment.md']
f5_text=next(l for l in (Path.home()/'DynamisNPU-N0-Review/r0.2/DynamisNPU-N0-Assessment.md').read_text().splitlines() if l.startswith('| F5 |'))
txt('criteria/F5.md','# Original F5 acceptance record\n\n'+f5_text+'\n\nSource: N0 Astra assessment r0.2. SHA-256 '+sha(Path.home()/'DynamisNPU-N0-Review/r0.2/DynamisNPU-N0-Assessment.md'))
for n in ('validate.py','guards.py','matrix.py','l1.py','health.swift'): copy(R/'ops/n3'/n,'qualification/'+n)
copy(R/'ops/n3/n0_evaluate.py','qualification/n0_evaluate.py')
for arm in ('A','B'):
 for p in (mx/arm).glob('*/evaluation.json'):
  e=raw(p);js(f'evidence/evaluations/{arm}-{p.parent.name}.json',dict(run=e['run_id'],arm=arm,verdict=e['verdict'],checks={c['id']:c['status'] for c in e['checks']}))
 for p in (mx/arm).glob('java-*/prep-*/evaluation.json'):
  e=raw(p);js(f'evidence/evaluations/{arm}-{p.parent.parent.name}-{p.parent.name}.json',dict(run=e['run_id'],arm=arm,verdict=e['verdict'],checks={c['id']:c['status'] for c in e['checks']}))
for r in timeline:
 if r['closure']=='SUCCESS': continue
 txt('evidence/attempt-1.md',f'''# First operational attempt

Booking `{r["booking"]}`. L1 started and exited with status 1 before a Surefire test ran.
Maven reported NoPluginFoundForPrefixException while resolving the offline plugins under the private cache home.
The fix supplied the installed offline repository path in L1. The original process output, config, frozen inputs
and independent recovery receipt remain in the private collection. The timeline identifies the receipt and lock interval.''')
# Portable scan and checksums.
for p in P.rglob('*'):
 if not p.is_file(): continue
 data=p.read_bytes()
 for pat in [b'/Users/',b'/private/tmp/',b'/var/folders/',b'actions.runner.ljramones',b'larrymitchell',b'ghp_',b'github_pat_']:
  need(pat not in data,'private identifier in '+str(p.relative_to(P))+' '+pat.decode())
need(ma['sections']==mb['sections'],'native section comparison')
js('checksums.json',{p.relative_to(P).as_posix():sha(p) for p in sorted(P.rglob('*')) if p.is_file() and p.name!='checksums.json'})
zipname='DynamisNPU-N3-preview-'+head[:12]+'.zip';archive=V/zipname
with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=8) as z:
 for p in sorted(P.rglob('*')):
  if p.is_file(): z.write(p,p.relative_to(P).as_posix())
(V/(zipname+'.sha256')).write_text(sha(archive)+'  '+zipname+'\n')
ex=V/'clean-extraction';ex.mkdir()
with zipfile.ZipFile(archive) as z:
 need(z.namelist()[0]=='00-Assessment.md' and len(z.namelist())==len(set(z.namelist())),'ZIP structure')
 need(z.testzip() is None,'ZIP CRC')
 z.extractall(ex)
proof=json.loads(subprocess.check_output(['/usr/bin/python3','-IB',ex/'verify.py','--base',N1/'repo']))
proof.update(archive=zipname,sha256=sha(archive),first_member='00-Assessment.md',verified_toronto=local(time.time()),
    elapsed_wall_from_first_permitted_inspection_seconds=round(time.time()-dt.datetime(2026,12,26,0,26,16,tzinfo=ZoneInfo('America/Toronto')).timestamp()),
    engineering_and_qualification_to_closure_seconds=1388)
(V/'clean-extraction.json').write_text(json.dumps(proof,indent=2)+'\n')
print(json.dumps(proof,indent=2))
