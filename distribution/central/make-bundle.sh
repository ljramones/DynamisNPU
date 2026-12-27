#!/bin/sh
# Create the Central Portal upload bundle from a signed layout after offline verification.
# This script never uploads, publishes, tags or contacts a network service.
# Usage: make-bundle.sh <signed layout> <public keyring> <release key fingerprint> <new bundle.zip> [--deny-fingerprint FPR ...]
set -eu
umask 077
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
layout=$(CDPATH= cd -- "${1:?signed layout}" && pwd)
keyring=${2:?public keyring holding the release key}
fpr=${3:?release key fingerprint}
out=${4:?new bundle path}
shift 4
case "$out" in /*) ;; *) out="$PWD/$out" ;; esac
test ! -e "$out" || { echo "bundle exists: $out" >&2; exit 1; }
python3 -I "$here/verify-layout.py" "$layout" --signed --keyring "$keyring" --expect-fingerprint "$fpr" "$@"
(cd "$layout" && find org -type f | LC_ALL=C sort | zip -X -q "$out" -@)
unzip -Z1 "$out"
shasum -a 256 "$out"
