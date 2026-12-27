#!/bin/sh
# Build the local Maven repository layout for org.dynamisengine:dynamis-npu:0.1.0 from a release commit.
# This script never deploys, signs, uploads or tags. Publication is a separate owner decision.
#
# Usage: JAVA_HOME=<JDK 25> build-layout.sh <git repository or bundle> <release commit> <new work dir> <new layout dir> \
#            [expected identity.json]
#
# The layout directory receives the Maven layout, identity.json (commit, tree and SHA-256 of every artifact),
# dependencies.cdx.json and SHA256SUMS. With an expected identity, any difference stops the build: a different
# runtime artifact is a different candidate and needs its own qualification.
set -eu
umask 077
src=${1:?git repository or bundle that contains the release commit}
commit=${2:?release commit}
work=${3:?new work directory}
out=${4:?new layout directory}
expected=${5:-}
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
: "${JAVA_HOME:?set JAVA_HOME to JDK 25}"
MVN=${MVN:-mvn}
test ! -e "$work" || { echo "work directory exists: $work" >&2; exit 1; }
test ! -e "$out" || { echo "layout directory exists: $out" >&2; exit 1; }
mkdir -p "$work"
git clone -q --no-local "$src" "$work/src"
git -C "$work/src" checkout -q --detach "$commit"
git -C "$work/src" remote set-url --push origin DISABLED
export PATH="$JAVA_HOME/bin:$PATH"
# Compile only: tests run in the separate functional qualification. No model calls.
(cd "$work/src" && "$MVN" -o -B -DskipTests=true -Ddynamisnpu.model-calls=false package) > "$work/package.log" 2>&1
(cd "$work/src" && "$MVN" -o -B -DskipTests=true -Ddynamisnpu.model-calls=false \
    org.apache.maven.plugins:maven-source-plugin:3.3.1:jar-no-fork \
    org.apache.maven.plugins:maven-javadoc-plugin:3.12.0:jar) > "$work/docs.log" 2>&1
test -z "$(git -C "$work/src" status --porcelain --untracked-files=no)"
gav="$out/org/dynamisengine/dynamis-npu/0.1.0"
mkdir -p "$gav"
for c in '' -sources -javadoc; do cp "$work/src/target/dynamis-npu-0.1.0$c.jar" "$gav/"; done
cp "$work/src/distribution/consumer.pom.xml" "$gav/dynamis-npu-0.1.0.pom"
for f in "$gav"/*.jar "$gav"/*.pom; do
    md5 -q "$f" > "$f.md5"
    shasum -a 1 "$f" | cut -d' ' -f1 > "$f.sha1"
    shasum -a 256 "$f" | cut -d' ' -f1 > "$f.sha256"
    shasum -a 512 "$f" | cut -d' ' -f1 > "$f.sha512"
done
python3 -I "$here/inventory.py" identity "$work/src" "$out" > "$out/identity.json"
python3 -I "$here/inventory.py" cyclonedx "$work/src" "$out" > "$out/dependencies.cdx.json"
if [ -n "$expected" ]; then
    python3 -I "$here/inventory.py" compare "$expected" "$out/identity.json" || { echo "identity differs from $expected" >&2; exit 1; }
fi
(cd "$out" && find . -type f ! -name SHA256SUMS | LC_ALL=C sort | sed 's#^\./##' | xargs shasum -a 256) > "$out/SHA256SUMS"
chmod -R a-w "$out"
echo "layout: $out"
