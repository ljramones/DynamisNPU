#!/usr/bin/env python3
"""Release identity and CycloneDX inventory for the dynamis-npu Maven layout. Offline; standard library only.

    inventory.py identity  <release checkout> <layout>   > identity.json
    inventory.py cyclonedx <release checkout> <layout>   > dependencies.cdx.json
    inventory.py compare   <expected identity.json> <actual identity.json>
"""
import hashlib
import json
import struct
import subprocess
import sys
import uuid
import zipfile
from pathlib import Path

GROUP, ARTIFACT, VERSION = 'org.dynamisengine', 'dynamis-npu', '0.1.0'
GAV = Path(*GROUP.split('.'), ARTIFACT, VERSION)
DYLIB = 'native/macos-aarch64/libdynamis_npu.dylib'
PURL = f'pkg:maven/{GROUP}/{ARTIFACT}@{VERSION}'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def macho_uuid(data):
    magic, _, _, _, ncmds, _, _, _ = struct.unpack_from('<IiiIIIII', data, 0)
    if magic != 0xFEEDFACF:
        raise ValueError('not a 64-bit little-endian Mach-O')
    offset = 32
    for _ in range(ncmds):
        cmd, size = struct.unpack_from('<II', data, offset)
        if cmd == 0x1B:  # LC_UUID
            return str(uuid.UUID(bytes=data[offset + 8:offset + 24])).upper()
        offset += size
    raise ValueError('no LC_UUID')


def git(checkout, *args):
    return subprocess.run(['git', '-C', str(checkout), *args], capture_output=True, text=True, check=True).stdout.strip()


def identity(checkout, layout):
    gav = Path(layout) / GAV
    artifacts = {p.name: {'sha256': sha(p.read_bytes()), 'bytes': p.stat().st_size}
                 for p in sorted(gav.iterdir()) if p.suffix in ('.jar', '.pom')}
    with zipfile.ZipFile(gav / f'{ARTIFACT}-{VERSION}.jar') as z:
        dylib = z.read(DYLIB)
        revision = z.read('native/macos-aarch64/build-revision.txt').decode().strip()
        packaged = z.read(DYLIB + '.sha256').decode().strip()
    legal = {}
    for name in artifacts:
        if name.endswith('.jar'):
            with zipfile.ZipFile(gav / name) as z:
                legal[name] = {f: sha(z.read('META-INF/' + f)) for f in ('LICENSE', 'NOTICE') if 'META-INF/' + f in z.namelist()}
    return {'coordinates': f'{GROUP}:{ARTIFACT}:{VERSION}', 'commit': git(checkout, 'rev-parse', 'HEAD'),
            'tree': git(checkout, 'rev-parse', 'HEAD^{tree}'), 'build_revision': revision, 'artifacts': artifacts,
            'dylib': {'sha256': sha(dylib), 'packaged_digest': packaged, 'uuid': macho_uuid(dylib), 'bytes': len(dylib)},
            'legal_in_jars': legal,
            'source_legal': {f: sha((Path(checkout) / f).read_bytes()) for f in ('LICENSE', 'NOTICE')}}


def cyclonedx(checkout, layout):
    ident = identity(checkout, layout)
    gav = Path(layout) / GAV
    with zipfile.ZipFile(gav / f'{ARTIFACT}-{VERSION}-javadoc.jar') as z:
        jquery = sha(z.read('script-files/jquery-3.7.1.min.js'))
        jquery_ui = sha(z.read('script-files/jquery-ui.min.js'))

    def hashes(value):
        return [{'alg': 'SHA-256', 'content': value}]

    def licenses(spdx):
        return [{'license': {'id': spdx}}]

    def props(**values):
        return [{'name': 'dynamisnpu:' + k.replace('_', '-'), 'value': v} for k, v in values.items()]

    def os_library(name, path):
        return {'type': 'framework' if '.framework' in path else 'library', 'bom-ref': 'os:' + name, 'name': name,
                'scope': 'required', 'properties': props(provided_by='macOS', install_name=path, shipped='false')}

    def tool(group, name, version, spdx, role):
        component = {'type': 'library' if group else 'application', 'bom-ref': f'{role}:{name}@{version}',
                     'name': name, 'version': version, 'scope': 'excluded', 'properties': props(role=role, shipped='false')}
        if spdx:
            component['licenses'] = licenses(spdx)
        if group:
            component.update(group=group, purl=f'pkg:maven/{group}/{name}@{version}')
        return component

    art = ident['artifacts']
    companions = [
        {'type': 'file', 'bom-ref': f'{PURL}?classifier=sources&type=jar', 'group': GROUP, 'name': f'{ARTIFACT}-sources',
         'version': VERSION, 'purl': f'{PURL}?classifier=sources&type=jar', 'licenses': licenses('Apache-2.0'),
         'hashes': hashes(art[f'{ARTIFACT}-{VERSION}-sources.jar']['sha256']),
         'properties': props(shipped='true', contents='Java sources, LICENSE, NOTICE')},
        {'type': 'file', 'bom-ref': f'{PURL}?classifier=javadoc&type=jar', 'group': GROUP, 'name': f'{ARTIFACT}-javadoc',
         'version': VERSION, 'purl': f'{PURL}?classifier=javadoc&type=jar', 'licenses': licenses('Apache-2.0'),
         'hashes': hashes(art[f'{ARTIFACT}-{VERSION}-javadoc.jar']['sha256']),
         'properties': props(shipped='true', generator='JDK 25 javadoc', notices='META-INF/LICENSE, META-INF/NOTICE, legal/'),
         'components': [
             {'type': 'library', 'bom-ref': 'pkg:npm/jquery@3.7.1', 'name': 'jquery', 'version': '3.7.1',
              'purl': 'pkg:npm/jquery@3.7.1', 'licenses': licenses('MIT'), 'hashes': hashes(jquery)},
             {'type': 'library', 'bom-ref': 'pkg:npm/jquery-ui@1.14.1', 'name': 'jquery-ui', 'version': '1.14.1',
              'purl': 'pkg:npm/jquery-ui@1.14.1', 'licenses': licenses('MIT'), 'hashes': hashes(jquery_ui)},
             {'type': 'file', 'bom-ref': 'javadoc:jdk-doclet-resources', 'name': 'JDK doclet scripts and stylesheet',
              'licenses': licenses('UPL-1.0')}]}]
    system = [os_library('Foundation', '/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation'),
              os_library('CoreFoundation', '/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation'),
              os_library('CoreAI', '/System/Library/Frameworks/CoreAI.framework/Versions/A/CoreAI'),
              os_library('libobjc', '/usr/lib/libobjc.A.dylib'), os_library('libSystem', '/usr/lib/libSystem.B.dylib'),
              os_library('Swift runtime', '/usr/lib/swift (libswiftCore, _Concurrency, Dispatch; weak: CoreFoundation, '
                                          'IOKit, Metal, ObjectiveC, XPC, _Builtin_float)')]
    runtime = [{'type': 'platform', 'bom-ref': 'runtime:jdk-25', 'name': 'Java SE 25 runtime (arm64)', 'version': '25',
                'scope': 'required', 'properties': props(provided_by='user', shipped='false')}]
    build = [tool('org.junit.jupiter', 'junit-jupiter', '5.13.4', 'EPL-2.0', 'test'),
             tool('org.assertj', 'assertj-core', '3.27.7', 'Apache-2.0', 'test'),
             tool(None, 'Apache Maven', '3.10.3', 'Apache-2.0', 'build-tool'),
             *[tool('org.apache.maven.plugins', a, v, 'Apache-2.0', 'build-plugin') for a, v in (
                 ('maven-enforcer-plugin', '3.5.0'), ('maven-resources-plugin', '3.5.0'),
                 ('maven-compiler-plugin', '3.14.1'), ('maven-surefire-plugin', '3.5.4'), ('maven-jar-plugin', '3.4.2'),
                 ('maven-source-plugin', '3.3.1'), ('maven-javadoc-plugin', '3.12.0'))],
             tool('org.codehaus.mojo', 'exec-maven-plugin', '3.5.0', 'Apache-2.0', 'build-plugin'),
             tool(None, 'Xcode', '27.2 (27B52)', None, 'build-tool'), tool(None, 'Swift', '6.4.2', 'Apache-2.0', 'build-tool'),
             tool(None, 'macOS SDK', '27.2', None, 'build-tool'),
             tool(None, 'Temurin JDK', '25.0.4+7', 'GPL-2.0-only WITH Classpath-exception-2.0', 'build-tool')]
    components = companions + system + runtime + build
    main_jar = art[f'{ARTIFACT}-{VERSION}.jar']['sha256']
    return {'bomFormat': 'CycloneDX', 'specVersion': '1.5', 'version': 1,
            'serialNumber': 'urn:uuid:' + str(uuid.uuid5(uuid.NAMESPACE_URL, PURL + '#' + main_jar)),
            'metadata': {'timestamp': '2026-12-27T00:00:00Z',
                         'properties': props(note='Engineering inventory for owner review; not legal clearance.'),
                         'component': {'type': 'library', 'bom-ref': PURL, 'group': GROUP, 'name': ARTIFACT, 'version': VERSION,
                                       'purl': PURL, 'licenses': licenses('Apache-2.0'), 'hashes': hashes(main_jar),
                                       'supplier': {'name': 'Cognitive Dynamics Inc.'},
                                       'copyright': 'Copyright 2026 Cognitive Dynamics Inc.',
                                       'properties': props(module='org.dynamisengine.npu', source_commit=ident['commit'],
                                                           pom_sha256=art[f'{ARTIFACT}-{VERSION}.pom']['sha256']),
                                       'components': [{'type': 'library', 'bom-ref': 'native:libdynamis_npu.dylib',
                                                       'name': 'libdynamis_npu.dylib', 'version': 'C ABI 2',
                                                       'licenses': licenses('Apache-2.0'), 'hashes': hashes(ident['dylib']['sha256']),
                                                       'properties': props(path=DYLIB, architecture='arm64', minimum_os='macOS 27.0',
                                                                           code_signature='ad hoc, linker-signed', uuid=ident['dylib']['uuid'],
                                                                           embedded_swift_runtime_portions='Apache-2.0 with Swift Runtime Library Exception')}]}},
            'components': components,
            'dependencies': [{'ref': PURL, 'dependsOn': ['native:libdynamis_npu.dylib', 'runtime:jdk-25']},
                             {'ref': 'native:libdynamis_npu.dylib', 'dependsOn': [c['bom-ref'] for c in system]}]}


def compare(expected, actual):
    a, b = json.loads(Path(expected).read_text()), json.loads(Path(actual).read_text())
    differences = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    print(json.dumps({'identical': not differences, 'differences': differences}))
    return 0 if not differences else 1


def main():
    command = sys.argv[1]
    if command == 'compare':
        return compare(sys.argv[2], sys.argv[3])
    result = {'identity': identity, 'cyclonedx': cyclonedx}[command](Path(sys.argv[2]), Path(sys.argv[3]))
    print(json.dumps(result, indent=1, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
