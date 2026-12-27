#!/bin/sh
# Build the DynamisNPU native bridge and its native tools.
#
#   native/build.sh <library-dir> <tools-dir>
#
# library-dir receives libdynamis_npu.dylib and libdynamis_npu.dylib.sha256
# (Maven passes target/classes/native/macos-aarch64 so the jar carries both;
# the Java loader verifies the extracted library against the digest).
#
# tools-dir receives, none of them packaged:
#   npu-native-check              the independent Swift comparator (source unchanged)
#   abi_check                     the C header check against the production library
#   libdynamis_npu_testhooks.dylib the same bridge sources built with -D DNPU_TEST_HOOKS
#   lifecycle_check               the offline lifecycle check, against the test-hook library
#   bridge_selftest               the pure self-test of the bridge's Foundation-only sources
#   stubs/*.dylib                 impostor libraries for the Java loader tests
#   symbols.txt                   the production library's exported dnpu_ symbols
#
# Building runs no model. Private build locations, when wanted, come from the
# environment: DNPU_SWIFT_SCRATCH (SwiftPM scratch path), DNPU_SWIFT_CACHE
# (SwiftPM cache, config and security paths) and DNPU_MODULE_CACHE (Swift and
# Clang module caches). Unset, SwiftPM and the compilers use their defaults.
set -eu

here=$(cd "$(dirname "$0")" && pwd)
lib_dir=${1:?usage: build.sh <library-dir> <tools-dir>}
tools_dir=${2:?usage: build.sh <library-dir> <tools-dir>}

set --
if [ -n "${DNPU_SWIFT_SCRATCH:-}" ]; then
    set -- "$@" --scratch-path "$DNPU_SWIFT_SCRATCH"
fi
if [ -n "${DNPU_SWIFT_CACHE:-}" ]; then
    set -- "$@" --cache-path "$DNPU_SWIFT_CACHE/cache" --config-path "$DNPU_SWIFT_CACHE/config" \
        --security-path "$DNPU_SWIFT_CACHE/security"
fi
module_flags=""
if [ -n "${DNPU_MODULE_CACHE:-}" ]; then
    export CLANG_MODULE_CACHE_PATH="$DNPU_MODULE_CACHE/clang"
    set -- "$@" -Xswiftc -module-cache-path -Xswiftc "$DNPU_MODULE_CACHE/swift"
    module_flags="-module-cache-path $DNPU_MODULE_CACHE/swift"
fi

swift build -c release --package-path "$here" "$@" --product npu-native-check
bin=$(swift build -c release --package-path "$here" "$@" --show-bin-path)

mkdir -p "$lib_dir" "$tools_dir/stubs"
revision=$(git -C "$here" rev-parse --verify HEAD 2>/dev/null || echo unknown)
if ! git -C "$here" diff --quiet HEAD -- ../src/main ../native ../pom.xml; then revision="$revision-modified"; fi
printf '%s\n' "$revision" > "$lib_dir/build-revision.txt"
# Resolve sources, settings, dependencies and product linkage through Package.swift.
# SwiftPM emits debugging information by default in release mode. Suppress it
# and normalize source references for a path-independent distribution.
swift build -v -c release --package-path "$here" "$@" --product dynamis_npu \
    -Xlinker -S -Xswiftc -gnone -Xswiftc -file-prefix-map -Xswiftc "$here=/DynamisNPU/native"
cp "$bin/libdynamis_npu.dylib" "$lib_dir/"
cp "$bin/npu-native-check" "$tools_dir/"
(cd "$lib_dir" && shasum -a 256 libdynamis_npu.dylib | cut -d' ' -f1 > libdynamis_npu.dylib.sha256)

# The exported surface must be exactly the header's functions, and no test hook.
nm -gU "$lib_dir/libdynamis_npu.dylib" | awk '{print $3}' | grep '^_dnpu_' | sed 's/^_//' | sort > "$tools_dir/symbols.txt"
grep -oE '\bdnpu_[a-z_]+\(' "$here/include/dynamis_npu.h" | tr -d '(' | sort -u > "$tools_dir/header-functions.txt"
if ! cmp -s "$tools_dir/symbols.txt" "$tools_dir/header-functions.txt"; then
    echo "build.sh: exported symbols differ from dynamis_npu.h:" >&2
    diff "$tools_dir/header-functions.txt" "$tools_dir/symbols.txt" >&2 || true
    exit 1
fi

# The test-hook library: identical sources plus DNPU_TEST_HOOKS. Never packaged.
# shellcheck disable=SC2086
xcrun swiftc -emit-library -O -swift-version 6 -module-name DynamisNPUBridge -D DNPU_TEST_HOOKS \
    -target arm64-apple-macosx27.0 $module_flags "$here"/Sources/DynamisNPUBridge/*.swift \
    -Xlinker -install_name -Xlinker @rpath/libdynamis_npu_testhooks.dylib \
    -o "$tools_dir/libdynamis_npu_testhooks.dylib"

# The pure self-test: the bridge's Foundation-only sources plus tests/selftest. No Core AI.
src="$here/Sources/DynamisNPUBridge"
# shellcheck disable=SC2086
xcrun swiftc -O -swift-version 6 -target arm64-apple-macosx27.0 $module_flags \
    "$src/Status.swift" "$src/HandleTable.swift" "$src/Layout.swift" "$src/Policy.swift" \
    "$here/tests/selftest/main.swift" -o "$tools_dir/bridge_selftest"

xcrun clang -std=c11 -Wall -Wextra -Werror -I "$here/include" "$here/tests/abi_check.c" \
    -L "$lib_dir" -ldynamis_npu -Wl,-rpath,"$lib_dir" -o "$tools_dir/abi_check"
xcrun clang -std=c11 -Wall -Wextra -Werror -O1 -I "$here/include" -I "$here/tests" "$here/tests/lifecycle_check.c" \
    -L "$tools_dir" -ldynamis_npu_testhooks -Wl,-rpath,"$tools_dir" -o "$tools_dir/lifecycle_check"

for variant in ABI1 ABI3 NO_FEATURES IMPOSTOR NOT_A_BRIDGE; do
    name=$(echo "$variant" | tr 'A-Z_' 'a-z-')
    xcrun clang -std=c11 -Wall -Wextra -Werror -dynamiclib -D "STUB_$variant" "$here/tests/stubs/loader_stub.c" \
        -o "$tools_dir/stubs/$name.dylib"
done
