#!/bin/sh
set -eu
repo=${1:?supply the private Maven repository used at install}
gav="$repo/org/dynamisengine/dynamis-npu/0.1.0-SNAPSHOT"
dist=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
guard="$gav.installing"
mkdir "$guard" || exit 1
trap 'rmdir "$guard"' EXIT
for ext in jar pom; do cmp "$gav/dynamis-npu-0.1.0-SNAPSHOT.$ext" "$dist/dynamis-npu-0.1.0-SNAPSHOT.$ext"; done
# Refuse removal when other files are present. Preserve the installed state on failure.
count=$(ls -A "$gav" | wc -l)
[ "$count" -eq 2 ] || { echo 'Version directory contains additional files; preserving it.' >&2; exit 1; }
mv "$gav" "$guard/version"
rm "$guard/version/dynamis-npu-0.1.0-SNAPSHOT.jar" "$guard/version/dynamis-npu-0.1.0-SNAPSHOT.pom"
rmdir "$guard/version"
