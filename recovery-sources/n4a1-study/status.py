from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import json, os, sys
root = Path.home() / 'DynamisNPU-N1'
lab = root / 'n4a1-20261226'
lab.mkdir(exist_ok=True, mode=0o700)
event = dict(time=datetime.now(ZoneInfo('America/Toronto')).isoformat(), stage=sys.argv[1], detail=sys.argv[2])
for path in [root/'notices/N4a1-live-notices.jsonl', lab/'status.jsonl']:
    with path.open('a') as out:
        out.write(json.dumps(event)+'\n')
        out.flush()
        os.fsync(out.fileno())
    assert json.loads(path.read_text().splitlines()[-1]) == event
print(lab/'status.jsonl')
