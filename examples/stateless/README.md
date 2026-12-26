# Standalone stateless prediction

Use Java 25 on Apple silicon with macOS 27 and its Core AI runtime. Start in an external directory containing
the production JAR as `preview.jar`, this example and the frozen tiny-mlp fixture as `fixture/`.
The JAR carries its native library. The loader extracts it into a private directory and checks its digest.
Use the documented native-access grant scoped to the library module.

```sh
javac --release 25 --module-path preview.jar --add-modules org.dynamisengine.npu Example.java
java --enable-native-access=org.dynamisengine.npu --module-path preview.jar --add-modules org.dynamisengine.npu Example discover
java --enable-native-access=org.dynamisengine.npu --module-path preview.jar --add-modules org.dynamisengine.npu Example fixture cpu-only cpu-results 2
java --enable-native-access=org.dynamisengine.npu --module-path preview.jar --add-modules org.dynamisengine.npu Example fixture prefer-neural-engine preferred-results 2
```

Each invocation of the example creates a fresh output directory. In this qualification the last two commands
run inside the P2 booking. The preferred policy permits GPU fallback. Actual placement is unknown.
