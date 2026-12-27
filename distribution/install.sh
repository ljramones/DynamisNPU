#!/bin/sh
set -eu
umask 077
dist=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
repo=${1:?supply a new private Maven repository directory}
mkdir -p "$repo"
gav="$repo/org/dynamisengine/dynamis-npu/0.1.0-SNAPSHOT"
test ! -e "$gav" || { echo 'The exact version is already installed.' >&2; exit 1; }
(cd "$dist" && shasum -a 256 -c SHA256SUMS)
mkdir -p "$(dirname "$gav")"
guard="$gav.installing"
mkdir "$guard" || exit 1
if [ -e "$gav" ]; then rmdir "$guard"; exit 1; fi
tmp=$(mktemp -d "$(dirname "$gav")/.n8-install.XXXXXXXX")
cleanup() {
    for name in dynamis-npu-0.1.0-SNAPSHOT.jar dynamis-npu-0.1.0-SNAPSHOT.pom; do
        if [ -f "$tmp/$name" ]; then rm "$tmp/$name"; fi
    done
    if [ -d "$tmp" ]; then rmdir "$tmp"; fi
    rmdir "$guard"
}
trap cleanup EXIT
cp "$dist/dynamis-npu-0.1.0-SNAPSHOT.jar" "$dist/dynamis-npu-0.1.0-SNAPSHOT.pom" "$tmp/"
mv "$tmp" "$gav"
