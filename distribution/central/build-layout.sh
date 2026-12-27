#!/bin/sh
# Build the local Maven repository layout for org.dynamisengine:dynamis-npu:0.1.0 from the release commit.
# This script never deploys, signs, uploads or tags. Publication is a separate owner decision.
# Usage: JAVA_HOME=<JDK 25> build-layout.sh <git repository or bundle> <new work dir> <new layout dir>
set -eu
umask 077
src=${1:?git repository or bundle that contains the release commit}
work=${2:?new work directory}
out=${3:?new layout directory}
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
: "${JAVA_HOME:?set JAVA_HOME to JDK 25}"
MVN=${MVN:-mvn}
RELEASE_COMMIT=96fa84212039714c9166aef9f689fce6ed2d6483
RELEASE_TREE=ac231cb1167c1e3f8854faedd06c8c006fe32764
# The qualified runtime JAR. A different digest means a different runtime artifact: stop and requalify.
JAR_SHA256=bc79d7a0596242f025798335aec8cdd930f114610d500dd37afb857caf5982b2
test ! -e "$work" || { echo "work directory exists: $work" >&2; exit 1; }
test ! -e "$out" || { echo "layout directory exists: $out" >&2; exit 1; }
mkdir -p "$work"
git clone -q --no-local "$src" "$work/src"
git -C "$work/src" checkout -q --detach "$RELEASE_COMMIT"
git -C "$work/src" remote set-url --push origin DISABLED
test "$(git -C "$work/src" rev-parse 'HEAD^{tree}')" = "$RELEASE_TREE"
export PATH="$JAVA_HOME/bin:$PATH"
# Same package invocation as the qualified N8.1 build: compile only, no tests, no model calls.
(cd "$work/src" && "$MVN" -o -B -DskipTests=true -Ddynamisnpu.model-calls=false package) > "$work/package.log" 2>&1
(cd "$work/src" && "$MVN" -o -B -DskipTests=true -Ddynamisnpu.model-calls=false \
    org.apache.maven.plugins:maven-source-plugin:3.3.1:jar-no-fork \
    org.apache.maven.plugins:maven-javadoc-plugin:3.12.0:jar) > "$work/docs.log" 2>&1
test -z "$(git -C "$work/src" status --porcelain --untracked-files=no)"
actual=$(shasum -a 256 "$work/src/target/dynamis-npu-0.1.0.jar" | cut -c1-64)
test "$actual" = "$JAR_SHA256" || { echo "runtime JAR $actual differs from the qualified $JAR_SHA256" >&2; exit 1; }
gav="$out/org/dynamisengine/dynamis-npu/0.1.0"
mkdir -p "$gav"
for c in '' -sources -javadoc; do cp "$work/src/target/dynamis-npu-0.1.0$c.jar" "$gav/"; done
cp "$here/../consumer.pom.xml" "$gav/dynamis-npu-0.1.0.pom"
for f in "$gav"/*.jar "$gav"/*.pom; do
    md5 -q "$f" > "$f.md5"
    shasum -a 1 "$f" | cut -d' ' -f1 > "$f.sha1"
    shasum -a 256 "$f" | cut -d' ' -f1 > "$f.sha256"
    shasum -a 512 "$f" | cut -d' ' -f1 > "$f.sha512"
done
(cd "$gav" && shasum -a 256 *.jar *.pom) > "$out/SHA256SUMS"
chmod -R a-w "$out"
echo "layout: $out"
