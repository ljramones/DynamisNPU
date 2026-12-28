#!/bin/sh
# Compiles the nine lessons, each on its own, against the released JAR. With --run, also runs each in a fresh JVM.
# Run from the working directory of docs/Getting-Started.md (it holds dynamis-npu-0.1.0.jar, fixture/ and examples/):
#   sh examples/verify.sh          compile only: no native code is loaded and no model is run
#   sh examples/verify.sh --run    compile, then run lessons 01 to 09 and report each exit status
# Exit status: 0 when every step passed, 1 otherwise.
JAR=dynamis-npu-0.1.0.jar
MOD="--module-path $JAR --add-modules org.dynamisengine.npu"
if [ ! -f "$JAR" ] || [ ! -d examples ]; then
  echo "Run this from the working directory that holds $JAR and examples/ (see docs/Getting-Started.md)." >&2
  exit 1
fi
if [ "$1" = "--run" ] && [ ! -d fixture/tiny-mlp.aimodel ]; then
  echo "fixture/ is missing: see docs/Getting-Started.md, step 4." >&2
  exit 1
fi
failed=0
for src in examples/0*/*.java; do
  lesson=$(basename "$(dirname "$src")")
  main=$(basename "$src" .java)
  if javac --release 25 $MOD -d "classes/$lesson" "$src"; then
    status="compiled"
    if [ "$1" = "--run" ]; then
      java $MOD --enable-native-access=org.dynamisengine.npu -cp "classes/$lesson" "$main" fixture > "classes/$lesson.out" 2>&1
      rc=$?
      if [ $rc -eq 0 ]; then status="passed"; else status="FAILED (exit $rc, see classes/$lesson.out)"; failed=1; fi
    fi
  else
    status="FAILED to compile"; failed=1
  fi
  echo "$lesson: $status"
done
exit $failed
