#!/bin/sh
# Build the DynamisNPU native bridge and its native tools.
#
#   native/build.sh <library-dir> <tools-dir>
#
# library-dir receives libdynamis_npu.dylib (Maven passes
# target/classes/native/macos-aarch64 so the jar carries it).
# tools-dir receives npu-native-check (the independent Swift comparator)
# and abi_check (the C header check). Neither is packaged.
set -eu

here=$(cd "$(dirname "$0")" && pwd)
lib_dir=${1:?usage: build.sh <library-dir> <tools-dir>}
tools_dir=${2:?usage: build.sh <library-dir> <tools-dir>}

swift build -c release --package-path "$here" --product dynamis_npu
swift build -c release --package-path "$here" --product npu-native-check
bin=$(swift build -c release --package-path "$here" --show-bin-path)

mkdir -p "$lib_dir" "$tools_dir"
cp "$bin/libdynamis_npu.dylib" "$lib_dir/"
cp "$bin/npu-native-check" "$tools_dir/"

xcrun clang -std=c11 -Wall -Wextra -Werror -I "$here/include" "$here/tests/abi_check.c" \
    -L "$lib_dir" -ldynamis_npu -Wl,-rpath,"$lib_dir" -o "$tools_dir/abi_check"
