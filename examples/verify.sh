#!/bin/sh
# Checks the nine core lessons, 01 to 09, against the released JAR. Lesson 10 is separate: see
# examples/10-sentence-embeddings/README.md.
#
# Run from the working directory of docs/Getting-Started.md (it holds dynamis-npu-0.1.0.jar, fixture/ and examples/):
#   sh examples/verify.sh          compile each lesson on its own; loads no native code and runs no model
#   sh examples/verify.sh --run    compile each lesson, then run each in a fresh JVM
#
# The source set must be exactly the nine files listed below, one per lesson directory. Each run compiles into a
# new, empty directory, so classes from an earlier run or another lesson are never used.
# Exit status: 0 when all nine compiled (and, with --run, all nine passed); 1 when the source set is wrong or any
# lesson failed; 2 for a usage error.
set -u

LESSONS='01-hello-npu/HelloNpu
02-inspect-model/InspectModel
03-first-inference/FirstInference
04-execution-policy/ExecutionPolicy
05-tensor-memory/TensorMemory
06-session-reuse/SessionReuse
07-error-handling/ErrorHandling
08-execution-receipts/ExecutionReceipts
09-performance/Performance'
SEPARATE=10-sentence-embeddings
JAR=dynamis-npu-0.1.0.jar
MODULE=org.dynamisengine.npu

usage() {
  echo "usage: sh examples/verify.sh [--run]" >&2
  exit 2
}
case $# in
  0) run=0 ;;
  1) [ "$1" = "--run" ] || usage; run=1 ;;
  *) usage ;;
esac

if [ ! -f "$JAR" ] || [ ! -d examples ]; then
  echo "Run this from the working directory that holds $JAR and examples/ (see docs/Getting-Started.md)." >&2
  exit 1
fi
if [ "$run" -eq 1 ] && [ ! -d fixture/tiny-mlp.aimodel ]; then
  echo "fixture/ is missing: see \"Get the test model\" in docs/Getting-Started.md." >&2
  exit 1
fi

# 1. The source set: exactly one expected .java file in each of the nine lesson directories, and nothing else.
total=0
problems=0
listed=' '
for entry in $LESSONS; do
  total=$((total + 1))
  lesson=${entry%/*}
  case $listed in *" $lesson "*) echo "inventory lists $lesson twice" >&2; problems=$((problems + 1)) ;; esac
  listed="$listed$lesson "
done
if [ "$total" -ne 9 ]; then
  echo "the lesson inventory lists $total lessons, not 9" >&2
  problems=$((problems + 1))
fi
for entry in $LESSONS; do
  lesson=${entry%/*}
  main=${entry#*/}
  if [ ! -f "examples/$lesson/$main.java" ]; then
    echo "missing lesson source: examples/$lesson/$main.java" >&2
    problems=$((problems + 1))
  fi
  for src in "examples/$lesson"/*.java; do
    [ -e "$src" ] || continue
    if [ "$src" != "examples/$lesson/$main.java" ]; then
      echo "unexpected source in a lesson directory: $src" >&2
      problems=$((problems + 1))
    fi
  done
done
for dir in examples/[0-9][0-9]-*; do
  [ -e "$dir" ] || continue
  name=${dir#examples/}
  [ "$name" = "$SEPARATE" ] && continue
  case $listed in
    *" $name "*) ;;
    *) echo "unexpected lesson directory: $dir" >&2; problems=$((problems + 1)) ;;
  esac
done
for src in examples/*.java; do
  [ -e "$src" ] || continue
  echo "unexpected source: $src" >&2
  problems=$((problems + 1))
done
if [ "$problems" -ne 0 ]; then
  echo "Source set check failed ($problems problems): expected exactly the nine lesson sources listed in examples/verify.sh." >&2
  exit 1
fi

# 2. Compile each lesson on its own into a new, empty directory; with --run, run it in a fresh JVM.
tmp=${TMPDIR:-/tmp}
out=$(mktemp -d "${tmp%/}/dynamis-npu-verify.XXXXXX") || exit 1
compiled=0
ran=0
passed=0
for entry in $LESSONS; do
  lesson=${entry%/*}
  main=${entry#*/}
  if javac --release 25 --module-path "$JAR" --add-modules "$MODULE" -d "$out/classes/$lesson" "examples/$lesson/$main.java"; then
    compiled=$((compiled + 1))
    status="compiled"
    if [ "$run" -eq 1 ]; then
      ran=$((ran + 1))
      java --module-path "$JAR" --add-modules "$MODULE" --enable-native-access="$MODULE" \
        -cp "$out/classes/$lesson" "$main" fixture > "$out/$lesson.out" 2>&1
      rc=$?
      if [ "$rc" -eq 0 ]; then
        passed=$((passed + 1))
        status="passed"
      else
        status="FAILED (exit $rc, output in $out/$lesson.out)"
      fi
    fi
  else
    status="FAILED to compile"
  fi
  echo "$lesson: $status"
done

echo "Compiled $compiled of 9 lessons."
if [ "$run" -eq 1 ]; then
  echo "Ran $ran of 9 lessons: $passed passed, $((ran - passed)) failed."
else
  echo "Ran 0 of 9 lessons: compile only (use --run to run them)."
fi
echo "Classes and output: $out"
if [ "$compiled" -eq 9 ] && { [ "$run" -eq 0 ] || [ "$passed" -eq 9 ]; }; then
  exit 0
fi
exit 1
