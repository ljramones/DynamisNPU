# Using DynamisNPU from Maven

**Objective.** Build and run lesson 03 as a Maven project that depends on `org.dynamisengine:dynamis-npu:0.1.0`.

DynamisNPU 0.1.0 is distributed through GitHub Releases, not Maven Central. You install the released files into a local Maven repository first. This walk-through uses a throwaway repository inside `npu-work`, so your own Maven repository (`.m2` in your home directory) is not touched. Delete `maven-repo/` to remove it.

**Prerequisites.**

- [Getting Started](../../docs/Getting-Started.md) through “Get the test model”: `npu-work` holds the verified release files, `fixture/` and `examples/`.
- Maven 3.9 or later (tested with 3.10.3).
- Network access to Maven Central for four build plugins on first use: `maven-install-plugin` 3.1.4, `maven-resources-plugin` 3.3.1, `maven-compiler-plugin` 3.14.0 and `maven-dependency-plugin` 3.8.1. The DynamisNPU library itself comes only from the files you verified.

**Working directory:** `npu-work`.

## 1. Install the release into a throwaway repository

The install runs only if the checksums pass:

```sh
REPO="$PWD/maven-repo"
shasum -a 256 -c SHA256SUMS && mvn -B -q -Dmaven.repo.local="$REPO" \
  org.apache.maven.plugins:maven-install-plugin:3.1.4:install-file \
  -Dfile=dynamis-npu-0.1.0.jar -DpomFile=dynamis-npu-0.1.0.pom \
  -Dsources=dynamis-npu-0.1.0-sources.jar -Djavadoc=dynamis-npu-0.1.0-javadoc.jar
```

## 2. Compile and resolve the class path

[`pom.xml`](pom.xml) declares the dependency and compiles `../03-first-inference` in place:

```sh
mvn -B -q -f examples/maven-consumer/pom.xml -Dmaven.repo.local="$REPO" compile \
  org.apache.maven.plugins:maven-dependency-plugin:3.8.1:build-classpath -Dmdep.outputFile="$PWD/npu.path"
```

`npu.path` now names exactly one file: `dynamis-npu-0.1.0.jar` inside `maven-repo`.

## 3. Run

```sh
java --module-path "$(cat npu.path)" --add-modules org.dynamisengine.npu \
  --enable-native-access=org.dynamisengine.npu -cp examples/maven-consumer/target/classes FirstInference fixture
```

The output is the same as lesson 03's and ends in `PASS`.

**Explanation.** Maven compiles against the installed JAR and its POM, which declares no dependencies. At run time the library must still be on the **module path** with `--add-modules`, and native access must be granted to its module, exactly as with plain `java`.

**Common failure.** `Could not find artifact org.dynamisengine:dynamis-npu:jar:0.1.0`: step 1 was skipped, or `REPO` was not set in the same shell. Run both steps in one terminal session.
