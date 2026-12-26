import hashlib, json, os, tempfile
from pathlib import Path

def sha(p):
    with Path(p).open('rb') as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def need(t,msg):
    if not t: raise ValueError(msg)

def write_json(p,data):
    with Path(p).open('x') as f:
        json.dump(data,f,indent=2,sort_keys=True,allow_nan=False)
        f.flush(); os.fsync(f.fileno())

def writable(d):
    d=Path(d)
    with tempfile.NamedTemporaryFile(dir=d) as f:
        f.write(b'N3 access check'); f.flush(); os.fsync(f.fileno())
        need(Path(f.name).read_bytes()==b'N3 access check','log readback '+str(d))
