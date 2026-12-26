#!/bin/sh
# N1 read-only coordination gate (corrected for review finding R2). Changes nothing on the host.
#
#   gate.sh [label]
#
# Runs p2/n1_hostprobe.py against the canonical register, lock, marker and process table and appends one JSON
# line to the N1 gate log. Exit status: 0 CLEAR, 3 PROTECTED (a detected CI worker blocks), 4 UNKNOWN (any failed
# or ambiguous inspection: defer). The reviewed version is preserved as p2/gate.sh.reviewed.
exec /usr/bin/python3 -I "$(dirname "$0")/p2/n1_hostprobe.py" gate "${1:-check}"
