from pathlib import Path
import os, subprocess, hashlib, shutil, json, re, time
os.umask(0o077)
home=Path.home(); lab=home/'DynamisNPU-N1'; src=lab/'repo'; rec=Path('recovery').resolve()
def git(*args,cwd=src):
    return subprocess.check_output(['git','--no-optional-locks',*args],cwd=cwd)
def digest(p): return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def check(test,reason):
    if not test: raise ValueError(reason)
base='f7b210e111743575b302cd2168ddce0aac0e7219'; tree='3572eccce03e6d92beadd2238b381eb27853ac8c'
check(git('rev-parse','HEAD','HEAD^{tree}').decode().splitlines()==[base,tree],'identity conflict')
jar=next((lab/'cache/n2-l1-f7b210e11174/target').glob('*.jar')); archive=next((lab/'review-n2c').glob('*.zip'))
check(digest(jar)=='c42c78e7b37f2fc1e1dfe149ebca636be1ff7e3ed46c3ef396b7a2cc7462f290' and digest(archive)=='b7bc2ac3457df5a0b88677d23d8e2f05d7381e8813d026371d77759eb6929b90','artifact identity conflict')
for name,args in {'staged.patch':['diff','--cached','--binary','--full-index'],'unstaged.patch':['diff','--binary','--full-index'],'refs':['show-ref'],'worktrees':['worktree','list','--porcelain'],'index':['ls-files','--stage'],'head':['rev-parse','HEAD','HEAD^{tree}'],'reflog':['reflog','--all','--date=iso'],'stashes':['stash','list'],'status':['status','--porcelain=v2','--branch','-uall'],'untracked':['ls-files','--others','--exclude-standard','-z'],'identities':['log','--all','--format=%H %T %P %an <%ae> %aI %s']}.items(): (rec/name).write_bytes(git(*args))
for p in git('ls-files','--others','--exclude-standard','-z').split(b'\0'):
    if p:
        rel=os.fsdecode(p); dest=rec/'untracked-files'/rel; dest.parent.mkdir(exist_ok=True,parents=True); shutil.copy2(src/rel,dest,follow_symlinks=False)
(rec/'remotes').write_text(re.sub(r'(https?://)[^/@\s]+@',r'\1',git('remote','-v').decode()))
git('bundle','create',str(rec/'history.bundle'),'--all')
for folder in ['tools','consumer-n2c','consumer-r1','intake','review-n2c','review-n2c-src','notices','evidence-n2c/20-live']:
    shutil.copytree(lab/folder,rec/'prior'/folder,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
shutil.copy2(jar,rec/jar.name)
shutil.copy2(home/'Downloads/DynamisNPU-N3-Engineering-Takeover-Commission.md',rec/'commission.md')
shutil.copy2(lab/'logs/gate.jsonl',rec/'gate-log.jsonl')
with (rec/'evidence-inventory.jsonl').open('w') as f:
    for folder in ['runs-n2c','evidence-n2c','evidence-n2','runs-n2','review-n2c','review-n2']:
        for root,dirs,files in os.walk(lab/folder):
            for name in files:
                p=Path(root)/name; s=p.lstat()
                f.write(json.dumps([str(p.relative_to(lab)),s.st_size,oct(s.st_mode),s.st_mtime_ns,os.readlink(p) if p.is_symlink() else None])+'\n')
with (rec/'checksums').open('w') as out:
    for p in sorted(rec.rglob('*')):
        if p.is_file() and p.name!='checksums': out.write(digest(p)+'  '+str(p.relative_to(rec))+'\n')
git('bundle','verify',str(rec/'history.bundle'))
target=Path('repo').resolve()
git('clone','-q','-b','n2-tensor-transport',str(rec/'history.bundle'),str(target))
git('remote','set-url','--push','origin','DISABLED',cwd=target)
check(git('rev-parse','HEAD^{tree}',cwd=target).decode().strip()==tree,'independent clone mismatch')
check(not any((rec/k).stat().st_size for k in ('staged.patch','unstaged.patch','untracked')),'unexpected pending edits')
git('branch','n2-accepted-rollback',base,cwd=target)
git('switch','-c','n3-stateless-preview',cwd=target)
git('commit','--allow-empty','-m','Record recovery checkpoint from verified N2 baseline',cwd=target)
print('Verified accepted N2 artifacts, history and recovery clone.',target)
