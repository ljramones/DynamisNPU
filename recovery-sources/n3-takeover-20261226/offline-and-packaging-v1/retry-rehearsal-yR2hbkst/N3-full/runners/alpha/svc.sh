#!/bin/sh
SVC_NAME="actions.runner.standin.alpha"
case "$1" in
  stop) echo stopped > "/private/tmp/dynamis-n3-ixFGaoGg/retry-rehearsal-yR2hbkst/standins/N3-full/launchd/alpha" ;;
  start) echo running > "/private/tmp/dynamis-n3-ixFGaoGg/retry-rehearsal-yR2hbkst/standins/N3-full/launchd/alpha" ;;
  *) exit 2 ;;
esac
