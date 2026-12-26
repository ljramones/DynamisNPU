#!/bin/sh
SVC_NAME="actions.runner.standin.beta"
case "$1" in
  stop) echo stopped > "/private/tmp/dynamis-n3-ixFGaoGg/retry-rehearsal-yR2hbkst/standins/S28/launchd/beta" ;;
  start) echo running > "/private/tmp/dynamis-n3-ixFGaoGg/retry-rehearsal-yR2hbkst/standins/S28/launchd/beta" ;;
  *) exit 2 ;;
esac
