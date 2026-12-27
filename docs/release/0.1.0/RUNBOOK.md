# DynamisNPU 0.1.0 publication runbook and rollback plan

This runbook prepares and verifies everything locally. Only the release owner performs the steps that leave the machine, which are marked **OWNER**. No script in `distribution/central` uploads, deploys, tags or contacts a network service. The project POM has no deployment or signing plugins, so `mvn deploy` has nowhere to publish.

## 0. Gates before starting

| Gate | Check |
|---|---|
| Publication decision | The release owner has explicitly approved publishing 0.1.0 to Maven Central. |
| Rights | Owner decisions on the copyright notice, NOTICE file and developer entry are recorded (see `RIGHTS.md`). |
| Namespace | **OWNER**: in the Central Portal, `org.dynamisengine` shows *Verified*. The namespace already publishes other components. |
| Release key | **OWNER**: a passphrase-protected OpenPGP key that you control, published to `keyserver.ubuntu.com` or `keys.openpgp.org`. Record its full fingerprint in the release notes. Never use a rehearsal key. |
| Source | A repository or bundle containing commit `96fa84212039714c9166aef9f689fce6ed2d6483`. |
| Quiet windows | No protected hardware window is active. The build runs `swiftc` and `mvn` on the host. |

## 1. Build the layout (offline, unsigned)

    export JAVA_HOME=/Library/Java/JavaVirtualMachines/temurin-25.jdk/Contents/Home
    sh distribution/central/build-layout.sh <repository-or-bundle> <new-work-dir> <new-layout-dir>
    python3 -I distribution/central/verify-layout.py <new-layout-dir> --unsigned

`build-layout.sh` checks out the release commit and runs the same compile-only Maven invocation that produced the qualified JAR. It stops if the runtime JAR is not `bc79d7a0…82b2`. A different runtime JAR is a different candidate, so stop and requalify. The layout contains the JAR, sources JAR, Javadoc JAR and POM, each with `.md5`, `.sha1`, `.sha256` and `.sha512` files.

## 2. Sign (**OWNER**, local)

    cp -R <new-layout-dir> <signed-dir> && chmod -R u+w <signed-dir>
    cd <signed-dir>/org/dynamisengine/dynamis-npu/0.1.0
    for f in *.jar *.pom; do gpg --local-user <FINGERPRINT> --armor --detach-sign "$f"; done
    gpg --export <FINGERPRINT> > <release-pub.gpg>

Enter the passphrase only at the pinentry prompt. Do not script it, store it or export the secret key. Central needs no signatures on checksum files.

## 3. Verify and bundle (offline)

    python3 -I distribution/central/verify-layout.py <signed-dir> --signed \
        --keyring <release-pub.gpg> --expect-fingerprint <FINGERPRINT> \
        --deny-fingerprint <each rehearsal fingerprint>
    sh distribution/central/make-bundle.sh <signed-dir> <release-pub.gpg> <FINGERPRINT> <bundle.zip> \
        --deny-fingerprint <each rehearsal fingerprint>

The verifier requires exactly 24 files. It checks every checksum, the runtime JAR identity, the embedded dylib digest, the build revision, the companion JARs, the POM's required elements and the absence of private paths. It also requires every signature to verify against the expected fingerprint, and it refuses deny-listed keys. `make-bundle.sh` repeats the verification before writing the ZIP.

## 4. Upload and publish (**OWNER**, external)

1. Central Portal → *Publish Component* → upload `<bundle.zip>`. Keep the default user-managed publishing. Do not choose automatic publishing.
2. Wait for *Validated*. Read every validation message.
3. Decide: **Publish**, or **Drop**. A validated or failed deployment can still be dropped. Once published, the component cannot be changed or removed.

## 5. After publication

1. Resolve `org.dynamisengine:dynamis-npu:0.1.0` from Central into a fresh local repository. Compare its SHA-256 with `RELEASE-NOTES.md`, then run `gpg --verify` on each `.asc` against the published fingerprint.
2. On a clean Mac matching `PLATFORM.md`, run the external example without arguments. It should print ABI 2 and payload digest `b08cb133…09cb`.
3. Optional GitHub companion (**OWNER**): publish the release source and the tag of your choice. The POM's `scm` element points to that repository.

## Rollback plan

| Stage | Action | Effect |
|---|---|---|
| Before upload | Delete the signed directory and bundle | Nothing external exists |
| Uploaded, not published | Portal → **Drop** the deployment | Removed before publication |
| Published | Central never removes or modifies a published component. Publish a corrected 0.1.1, and add an advisory to the README and release notes naming the affected version and its digest. | 0.1.0 stays resolvable, so consumers move by pin |
| Consumer rollback | Restore the previous dependency or remove this one, then restart the JVM | The library keeps no persistent cache. Extracted copies belong to their process and are deleted at normal exit. |
| Private local install | `sh remove.sh <repo>` | Removes exactly the installed JAR and POM, and refuses if other files are present |
| Release key compromise | **OWNER**: publish a revocation certificate to the keyservers, sign a new version with a new key, and announce both fingerprints | Existing signatures can no longer be trusted |

## Native signing (not part of 0.1.0)

Changing the dylib's signature changes its bytes. That changes the packaged digest resource and the runtime JAR, which makes it a new candidate that needs the full A3 qualification. Developer ID signing requires the Developer ID certificate, the Hardened Runtime and a secure timestamp. Notarization requires submitting a ZIP containing the signed dylib. A ticket cannot be stapled to a standalone binary or to a ZIP. In the JAR channel the extracted library carries no quarantine, so Gatekeeper is not expected to assess it. Under library validation only Apple-signed code or code from the host's own team can load, so a Developer ID signature from another team would not help. What admits the library is the JDK launcher's `disable-library-validation` entitlement.
