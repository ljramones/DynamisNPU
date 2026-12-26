"""Verify a sealed receipt set against an independently exported observation set."""
import hashlib
import json
from pathlib import Path

BIND = ('invocation_id','session_id','pid','process_start','artifact_sha256','policy_sha256',
        'preparation_key','candidate','jar_sha256','bridge_sha256')
PUBLIC_SOURCES = {'ane-hw-intervals','metal-gpu-intervals','mps-hw-intervals','os-signpost'}


def unique(pairs):
    row = {}
    for key, value in pairs:
        if key in row:
            raise ValueError('duplicate JSON member')
        row[key] = value
    return row


def decode(data):
    return json.loads(data, object_pairs_hook=unique)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def classify(raw, cohort, export, synthetic=False):
    """cohort is the independently sealed complete set of receipts for the process/trace."""
    receipt = decode(raw)
    outcome = dict(receipt_sha256=sha(raw), engineering_status=receipt['status'],
                   evidence='unknown', scope='none', devices='unknown', requirement='unmet')

    def finish(value, scope='none', devices='unknown'):
        return dict(outcome, evidence=value, scope=scope, devices=devices)

    if export is None:
        return finish('missing-observer')
    if export.get('schema') != 'dynamisnpu.observer/1' or receipt.get('schema') != 'dynamisnpu.prediction/2':
        return finish('quarantine-schema')
    if export.get('state') != 'complete' or not export.get('coverage_complete'):
        return finish('incomplete-observer')
    rows = [decode(item) for item in cohort]
    ids = [r['invocation_id'] for r in rows]
    if (len(ids) != len(set(ids)) or cohort.count(raw) != 1
            or export.get('receipt_set_sha256') != sorted(sha(item) for item in cohort)):
        return finish('quarantine-cohort')
    if not all(receipt.get(k) not in ('unknown', None, '') for k in BIND):
        return finish('quarantine-identity')
    attachment = export['binding']
    if attachment.get('receipt_sha256') != sha(raw) or any(attachment.get(k) != receipt[k] for k in BIND):
        return finish('quarantine-binding')
    events = export['events']
    if len({e['event_id'] for e in events}) != len(events):
        return finish('quarantine-duplicate')
    if not events:
        return finish('no-detection')
    if receipt['status'] != 'OK':
        return finish('no-successful-execution')
    interval = receipt['timing']['boundaries']
    begin, end = interval['submit'], interval['output']
    if begin >= end or export.get('clock') != 'aligned-to-receipt-nanoseconds':
        return finish('quarantine-clock')
    others = [r for r in rows if r['invocation_id'] != receipt['invocation_id'] and r['pid']==receipt['pid']
              and r['process_start']==receipt['process_start']]
    for r in others:
        t = r['timing']['boundaries']
        if 'submit' in t and t['submit'] < end and begin < t.get('output',t['receipt_snapshot']):
            return finish('quarantine-overlap')
    devices = set()
    linked = True
    for e in events:
        u = e.get('uncertainty_ns')
        if type(u) is not int or not 0 <= u <= 5_000_000:
            return finish('quarantine-uncertainty')
        if not (begin <= e['start_ns'] - u and e['start_ns'] < e['end_ns'] and e['end_ns'] + u <= end):
            return finish('quarantine-window')
        if e['kind'] != 'prediction':
            return finish('non-prediction')
        if e['device'] not in {'cpu','gpu','ane'}:
            return finish('unknown-device')
        if e['source'] == 'synthetic-device-event' and synthetic:
            if any(e.get(k) != receipt[k] for k in BIND):
                return finish('quarantine-event-identity')
        elif e['source'] in PUBLIC_SOURCES:
            linked = False
            if e.get('pid') is not None and (e['pid'],e.get('process_start')) != (receipt['pid'],receipt['process_start']):
                return finish('quarantine-foreign-process')
        else:
            return finish('unsupported-source')
        devices.add(e['device'])
    if not linked:
        if not export.get('controls_clean'):
            return finish('ambiguous-background')
        return finish('temporal-overlap-only','system-interval',sorted(devices))
    return finish('synthetic-attribution','synthetic-invocation',sorted(devices))


def verify(directory, synthetic=False):
    root = Path(directory)
    manifest = decode((root/'manifest.json').read_bytes())
    def member(name):
        if Path(name).name != name: raise ValueError('expected a local filename')
        data = (root/name).read_bytes()
        if sha(data) != manifest['members'][name]: raise ValueError('member hash mismatch')
        return data
    cohort = [member(name) for name in manifest['receipts']]
    return classify(member(manifest['target']), cohort, decode(member(manifest['observer'])), synthetic)


if __name__ == '__main__':
    import sys
    print(json.dumps(verify(sys.argv[1]),sort_keys=True))
