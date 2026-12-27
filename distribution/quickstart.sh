#!/bin/sh
set -eu
: "${N8_DIST:?set N8_DIST to the local distribution directory}"
: "${N8_REPO:?set N8_REPO to your isolated Maven repository}"
: "${JAVA_HOME:?set JAVA_HOME to JDK 25}"
jar="$N8_REPO/org/dynamisengine/dynamis-npu/0.1.0-SNAPSHOT/dynamis-npu-0.1.0-SNAPSHOT.jar"
exec "$JAVA_HOME/bin/java" --module-path "$jar" --add-modules org.dynamisengine.npu --enable-native-access=org.dynamisengine.npu "$N8_DIST/Example.java" "$@"
