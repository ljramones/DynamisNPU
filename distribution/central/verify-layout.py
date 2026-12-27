#!/usr/bin/env python3
"""Offline verifier for the org.dynamisengine:dynamis-npu:0.1.0 Maven repository layout.

Never contacts a network service. Exit status 0 only when every check passes.

    python3 -I verify-layout.py LAYOUT --identity IDENTITY.json --unsigned
    python3 -I verify-layout.py LAYOUT --identity IDENTITY.json --signed --keyring PUBRING.gpg \
                                --expect-fingerprint FPR [--deny-fingerprint FPR ...]

IDENTITY.json is the qualified candidate's identity (from build-layout.sh), kept outside the release commit.
"""
import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile

GROUP, ARTIFACT, VERSION = 'org.dynamisengine', 'dynamis-npu', '0.1.0'
APACHE_2_0_SHA256 = 'cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30'
DYLIB = 'native/macos-aarch64/libdynamis_npu.dylib'
PRIMARY = [f'{ARTIFACT}-{VERSION}{c}' for c in ('.jar', '-sources.jar', '-javadoc.jar', '.pom')]
SUMS = {'md5': hashlib.md5, 'sha1': hashlib.sha1, 'sha256': hashlib.sha256, 'sha512': hashlib.sha512}
PRIVATE = re.compile(rb'/Users/|/home/[a-z]|/private/(tmp|var)|/var/folders/|BEGIN PGP PRIVATE')
NS = '{http://maven.apache.org/POM/4.0.0}'


class Failure(Exception):
    pass


def need(condition, message):
    if not condition:
        raise Failure(message)


def scan_private(name, data):
    hit = PRIVATE.search(data)
    need(hit is None, f'{name}: private or secret marker {hit.group(0)!r}' if hit else '')


def check_pom(data):
    root = ET.fromstring(data)
    def text(path):
        return (root.findtext('/'.join(NS + part for part in path.split('/'))) or '').strip()

    need(text('modelVersion') == '4.0.0', 'POM modelVersion')
    need((text('groupId'), text('artifactId'), text('version')) == (GROUP, ARTIFACT, VERSION), 'POM coordinates')
    need(not VERSION.endswith('-SNAPSHOT'), 'SNAPSHOT version')
    for path in ('name', 'description', 'url', 'licenses/license/name', 'licenses/license/url',
                 'scm/connection', 'scm/url'):
        need(text(path), f'POM lacks {path}')
    developers = root.findall(f'{NS}developers/{NS}developer')
    need(developers and any(len(list(d)) for d in developers), 'POM lacks developer information')
    need(root.find(f'{NS}dependencies') is None, 'POM declares dependencies; expected none')
    need(root.find(f'{NS}build') is None and root.find(f'{NS}distributionManagement') is None,
         'POM carries build or deployment configuration')


def check_legal(name, z, ident):
    names = z.namelist()
    need('META-INF/LICENSE' in names and 'META-INF/NOTICE' in names, f'{name} lacks META-INF/LICENSE or NOTICE')
    need(hashlib.sha256(z.read('META-INF/LICENSE')).hexdigest() == APACHE_2_0_SHA256, f'{name} LICENSE is not Apache-2.0')
    need(hashlib.sha256(z.read('META-INF/NOTICE')).hexdigest() == ident['source_legal']['NOTICE'], f'{name} NOTICE differs')


def check_runtime_jar(data, ident):
    need(hashlib.sha256(data).hexdigest() == ident['artifacts'][PRIMARY[0]]['sha256'],
         'runtime JAR is not the qualified artifact')
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        need(z.testzip() is None, 'runtime JAR CRC failure')
        need(hashlib.sha256(z.read(DYLIB)).hexdigest() == ident['dylib']['sha256'], 'embedded dylib digest')
        need(z.read(DYLIB + '.sha256').decode().strip() == ident['dylib']['sha256'], 'packaged digest resource')
        need(z.read('native/macos-aarch64/build-revision.txt').decode().strip() == ident['commit'], 'build revision')
        check_legal(PRIMARY[0], z, ident)
        for info in z.infolist():
            if not info.filename.endswith('.dylib'):
                scan_private(info.filename, z.read(info))


def check_companion(name, data, required, ident):
    need(hashlib.sha256(data).hexdigest() == ident['artifacts'][name]['sha256'], f'{name} is not the qualified artifact')
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        need(z.testzip() is None, f'{name} CRC failure')
        check_legal(name, z, ident)
        names = set(z.namelist())
        need(required in names, f'{name} lacks {required}')
        need(not any(n.endswith(('.dylib', '.class')) for n in names), f'{name} carries binaries')
        for n in names:
            scan_private(f'{name}!{n}', z.read(n))


def gpgv(keyring, signature, payload):
    run = subprocess.run(['gpgv', '--status-fd', '1', '--keyring', keyring, signature, payload],
                         capture_output=True, text=True, env={'PATH': os.environ.get('PATH', '/usr/bin:/bin'),
                                                              'LC_ALL': 'C'})
    primary = [line.split()[-1] for line in run.stdout.splitlines() if line.startswith('[GNUPG:] VALIDSIG')]
    return run.returncode, primary[0] if primary else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('layout')
    parser.add_argument('--identity', required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--unsigned', action='store_true')
    mode.add_argument('--signed', action='store_true')
    parser.add_argument('--keyring')
    parser.add_argument('--expect-fingerprint')
    parser.add_argument('--deny-fingerprint', action='append', default=[])
    args = parser.parse_args()
    gav = os.path.join(args.layout, *GROUP.split('.'), ARTIFACT, VERSION)
    report = {'layout_files': None, 'checks': [], 'signatures': {}}
    try:
        with open(args.identity) as handle:
            ident = json.load(handle)
        need(ident.get('coordinates') == f'{GROUP}:{ARTIFACT}:{VERSION}', 'identity coordinates')
        need(ident['source_legal'].get('LICENSE') == APACHE_2_0_SHA256, 'identity LICENSE is not Apache-2.0')
        need(os.path.isdir(gav), f'missing {gav}')
        expected = set(PRIMARY) | {f'{p}.{a}' for p in PRIMARY for a in SUMS}
        if args.signed:
            need(args.keyring and args.expect_fingerprint, '--signed needs --keyring and --expect-fingerprint')
            expected |= {f'{p}.asc' for p in PRIMARY}
        actual = set(os.listdir(gav))
        need(actual == expected, f'file set differs: missing {sorted(expected - actual)} extra {sorted(actual - expected)}')
        report['layout_files'] = len(actual)
        data = {}
        for p in PRIMARY:
            with open(os.path.join(gav, p), 'rb') as handle:
                data[p] = handle.read()
            for algorithm, factory in SUMS.items():
                with open(os.path.join(gav, f'{p}.{algorithm}')) as handle:
                    recorded = handle.read().split()[0].lower()
                need(recorded == factory(data[p]).hexdigest(), f'{p}.{algorithm} mismatch')
        report['checks'].append('checksums')
        check_runtime_jar(data[PRIMARY[0]], ident)
        report['checks'].append('runtime-jar-identity')
        check_companion(PRIMARY[1], data[PRIMARY[1]], 'module-info.java', ident)
        check_companion(PRIMARY[2], data[PRIMARY[2]], 'index.html', ident)
        report['checks'].append('companions')
        scan_private(PRIMARY[3], data[PRIMARY[3]])
        need(hashlib.sha256(data[PRIMARY[3]]).hexdigest() == ident['artifacts'][PRIMARY[3]]['sha256'], 'POM is not the qualified one')
        check_pom(data[PRIMARY[3]])
        report['checks'].append('pom')
        if args.signed:
            deny = {f.upper().replace(' ', '') for f in args.deny_fingerprint}
            expect = args.expect_fingerprint.upper().replace(' ', '')
            need(expect not in deny, 'expected fingerprint is deny-listed')
            for p in PRIMARY:
                status, primary = gpgv(args.keyring, os.path.join(gav, p + '.asc'), os.path.join(gav, p))
                report['signatures'][p] = {'gpgv_status': status, 'primary': primary}
                need(status == 0 and primary, f'{p}.asc does not verify')
                need(primary.upper() not in deny, f'{p}.asc made by a deny-listed key')
                need(primary.upper() == expect, f'{p}.asc made by an unexpected key')
            report['checks'].append('signatures')
    except (Failure, OSError, KeyError, ValueError, zipfile.BadZipFile, ET.ParseError) as error:
        report['result'] = 'REJECT'
        report['reason'] = str(error)
        print(json.dumps(report, indent=1, sort_keys=True))
        return 1
    report['result'] = 'ACCEPT'
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
