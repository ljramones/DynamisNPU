#!/bin/sh
# LIVE VALIDATION PLAN L2: MODEL CALLS (CPU-only load and specialization; no inference).
# Do not run without authorization and a booking-free, gate-CLEAR host.
#   run-live-L2.sh <candidate-jar> <fixture-asset.aimodel> <receipts-dir> [repeats]
# Run run.sh first (it compiles the consumer). Each repeat is a fresh JVM.
set -u
here=$(cd "$(dirname "$0")" && pwd)
jar=${1:?candidate jar}
asset=${2:?tiny-mlp.aimodel}
out=${3:?receipts dir}
repeats=${4:-3}
mkdir -p "$out"
cmp -s "$jar" "$here/lib/dynamis-npu.jar" || { echo "lib/ does not hold this candidate jar; run run.sh first" >&2; exit 2; }
i=1
while [ "$i" -le "$repeats" ]; do
    java --enable-native-access=org.dynamisengine.npu --illegal-native-access=deny \
        -p "$here/lib:$here/out" -m external.consumer/external.consumer.Main inspect "$asset" \
        > "$out/inspect-$i.txt" 2>&1
    echo "exit=$?" >> "$out/inspect-$i.txt"
    i=$((i + 1))
done
