#!/bin/sh
# Clean external consumer of the DynamisNPU candidate jar (module path, JDK 25).
#   run.sh <candidate-jar> <receipts-dir>
# Every scenario runs in its own JVM. No scenario loads, specializes or runs a model.
set -u
here=$(cd "$(dirname "$0")" && pwd)
jar=${1:?candidate jar}
out=${2:?receipts dir}
rm -rf "$here/lib" "$here/lib-tampered" "$here/lib-nodigest" "$here/out" "$out"
mkdir -p "$here/lib" "$here/lib-tampered" "$here/lib-nodigest" "$here/out" "$out"
cp "$jar" "$here/lib/dynamis-npu.jar"
shasum -a 256 "$here/lib/dynamis-npu.jar" | sed "s#$here/##" > "$out/candidate-jar.sha256"
java -version > "$out/java-version.txt" 2>&1

python3 -I - "$here/lib/dynamis-npu.jar" "$here/lib-tampered/dynamis-npu.jar" "$here/lib-nodigest/dynamis-npu.jar" <<'PY'
import sys, zipfile
src, tampered, nodigest = sys.argv[1:4]
lib = "native/macos-aarch64/libdynamis_npu.dylib"
with zipfile.ZipFile(src) as z, zipfile.ZipFile(tampered, "w", zipfile.ZIP_DEFLATED) as t, \
        zipfile.ZipFile(nodigest, "w", zipfile.ZIP_DEFLATED) as n:
    for info in z.infolist():
        data = z.read(info.filename)
        def fresh():   # one ZipInfo per archive: writestr records offsets in it
            entry = zipfile.ZipInfo(info.filename, date_time=info.date_time)
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = info.external_attr
            return entry
        if info.filename == lib:
            flipped = bytearray(data); flipped[len(flipped) // 2] ^= 0x5A
            t.writestr(fresh(), bytes(flipped))
        else:
            t.writestr(fresh(), data)
        if info.filename != lib + ".sha256":
            n.writestr(fresh(), data)
PY

javac --release 25 -Xlint:all -p "$here/lib" -d "$here/out" $(find "$here/src" -name '*.java') > "$out/javac.txt" 2>&1
echo "javac exit $?" >> "$out/javac.txt"

run() {
    name=$1; shift
    "$@" > "$out/$name.txt" 2>&1
    echo "exit=$?" >> "$out/$name.txt"
}
scoped="--enable-native-access=org.dynamisengine.npu --illegal-native-access=deny"
# shellcheck disable=SC2086
run discover java $scoped -p "$here/lib:$here/out" -m external.consumer/external.consumer.Main discover
# shellcheck disable=SC2086
run refusals java $scoped -p "$here/lib:$here/out" -m external.consumer/external.consumer.Main refusals
# shellcheck disable=SC2086
run tampered-jar java $scoped -p "$here/lib-tampered:$here/out" -m external.consumer/external.consumer.Main unavailable
# shellcheck disable=SC2086
run missing-digest java $scoped -p "$here/lib-nodigest:$here/out" -m external.consumer/external.consumer.Main unavailable
# shellcheck disable=SC2086
run linux-portable-path java $scoped -Dos.name=Linux -p "$here/lib:$here/out" -m external.consumer/external.consumer.Main unavailable
# shellcheck disable=SC2086
run macos26 java $scoped -Dos.version=26.4 -p "$here/lib:$here/out" -m external.consumer/external.consumer.Main unavailable
run access-to-consumer-only java --enable-native-access=external.consumer --illegal-native-access=deny \
    -p "$here/lib:$here/out" -m external.consumer/external.consumer.Main unavailable
run default-access-flags java -p "$here/lib:$here/out" -m external.consumer/external.consumer.Main discover
