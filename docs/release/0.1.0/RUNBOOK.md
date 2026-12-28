# DynamisNPU 0.1.0 publication runbook and rollback plan

> **Status, 28 December 2026.** 0.1.0 was published through GitHub Releases only, as an unsigned annotated tag with SHA-256 checksums. The Maven Central and signing steps below were not performed. Central publication needs a separate owner decision.

This runbook prepares and verifies everything locally. Only the release owner performs the steps that leave the machine, which are marked **OWNER**. No script in `distribution/central` uploads, deploys, tags or contacts a network service. The project POM has no deployment or signing plugins, so `mvn deploy` has nowhere to publish.

The **release commit** is the reviewed source commit that builds the qualified JAR; the proposed tag `v0.1.0` names it. The **identity file** (`identity.json`) records that commit, its tree and the SHA-256 of every artifact. It comes from the qualified build and is kept with the candidate, outside the repository, because a commit cannot contain the digests of its own build.

## 0. Gates before starting

| Gate | Check |
|---|---|
| Publication decision | The release owner has explicitly approved publishing 0.1.0. |
| Qualification | The identity file belongs to a candidate that passed the full functional qualification, and Astra has accepted it. |
| Namespace | **OWNER**: in the Central Portal, `org.dynamisengine` shows *Verified*. The namespace already publishes other components. |
| Release key | **OWNER**: a dedicated OpenPGP release key (see section 6), published to `keyserver.ubuntu.com` or `keys.openpgp.org`. Record its full fingerprint in the release notes. Never use a rehearsal key. |
| Source | A repository or bundle containing the release commit. |
| Quiet windows | No protected hardware window is active. The build runs `swiftc` and `mvn` on the host. |

## 1. Build the layout (offline, unsigned)

    export JAVA_HOME=/Library/Java/JavaVirtualMachines/temurin-25.jdk/Contents/Home
    sh distribution/central/build-layout.sh <repository-or-bundle> <release-commit> <new-work-dir> <new-layout-dir> <qualified identity.json>
    python3 -I distribution/central/verify-layout.py <new-layout-dir> --identity <qualified identity.json> --unsigned

`build-layout.sh` checks out the release commit and runs the same compile-only Maven invocation that produced the qualified JAR. It stops if any artifact differs from the qualified identity; a different runtime JAR is a different candidate, so stop and requalify. The layout contains the JAR, sources JAR, Javadoc JAR and POM, each with `.md5`, `.sha1`, `.sha256` and `.sha512` files. It also contains `identity.json`, `dependencies.cdx.json` and `SHA256SUMS`, which are not uploaded.

## 2. Sign (**OWNER**, local)

    cp -R <new-layout-dir> <signed-dir> && chmod -R u+w <signed-dir>
    cd <signed-dir>/org/dynamisengine/dynamis-npu/0.1.0
    for f in *.jar *.pom; do gpg --local-user <FINGERPRINT> --armor --detach-sign "$f"; done
    gpg --export <FINGERPRINT> > <release-pub.gpg>

Enter the passphrase only at the pinentry prompt. Do not script it, store it or export the secret key. Central needs no signatures on checksum files.

## 3. Verify and bundle (offline)

    python3 -I distribution/central/verify-layout.py <signed-dir> --identity <qualified identity.json> --signed \
        --keyring <release-pub.gpg> --expect-fingerprint <FINGERPRINT> --deny-fingerprint <each rehearsal fingerprint>
    sh distribution/central/make-bundle.sh <signed-dir> <qualified identity.json> <release-pub.gpg> <FINGERPRINT> <bundle.zip> \
        --deny-fingerprint <each rehearsal fingerprint>

The verifier requires exactly 24 files in the version directory. It checks:
- every checksum;
- every artifact against the identity file;
- the embedded dylib digest and build revision;
- `META-INF/LICENSE` (Apache-2.0) and `META-INF/NOTICE` in every JAR;
- the POM's required elements;
- the absence of private paths.

It also requires every signature to verify against the expected fingerprint, and it refuses deny-listed keys. `make-bundle.sh` repeats the verification before writing the ZIP.

## 4. Reconcile public `main` and the source links (**OWNER**, before upload)

The POM's `url` and `scm` point to `https://github.com/ljramones/DynamisNPU`. At review time, public `main` held the original N0 history plus one later commit, which adds `AGENTS.md` and touches no file in the candidate. The release history is private.

1. Check the outgoing history first. Review every commit that would become public for private paths, credentials and non-redistributable material. Check the repository's visibility, its CI triggers and its `AGENTS.md` checkpoint rules.
2. Integrate the release commit into `main`. A merge of `main` into the release line is expected to be conflict-free: `git merge-tree` reported no conflicts at review time. Rerun it on the current `main`. The merge keeps `AGENTS.md`.
3. Push the release commit, `main` and the annotated tag `v0.1.0` on the **release commit** itself. Do not put the tag on the merge commit, because only the release commit reproduces the JAR.
4. Verify the links from a fresh clone of the public URL with no local object sharing:
   - `v0.1.0` resolves to the release commit and tree in `identity.json`;
   - `LICENSE` and `NOTICE` at that tag match the copies inside the JARs;
   - `build-layout.sh` run from that clone reproduces `identity.json` exactly;
   - the POM's `url`, `scm/url` and developer URL open publicly.

## 5. Upload and publish (**OWNER**, external)

1. Central Portal → *Publish Component* → upload `<bundle.zip>`. Keep the default user-managed publishing. Do not choose automatic publishing.
2. Wait for *Validated*. Read every validation message.
3. Decide: **Publish**, or **Drop**. A validated or failed deployment can still be dropped. Once published, the component cannot be changed or removed.

After publication:
1. Resolve `org.dynamisengine:dynamis-npu:0.1.0` from Central into a fresh local repository. Compare every file with `identity.json`, then run `gpg --verify` on each `.asc` against the published fingerprint.
2. On a clean Mac matching `PLATFORM.md`, run the external example without arguments. It should print ABI 2 and the payload digest from `identity.json`.
3. Publish the GitHub release notes for tag `v0.1.0`, with `identity.json`, `SHA256SUMS` and the key fingerprint.

## 6. Release key recommendation

- Use a dedicated OpenPGP key for DynamisNPU releases, not a personal or general-purpose key.
- Make it an Ed25519 primary key that certifies only. Give it a separate signing subkey with a fixed expiry, for example two years, and a strong passphrase.
- Before first use, create a revocation certificate and store it offline, apart from the key.
- Keep the primary key offline if practical, and sign with the subkey.
- Publish the public key to `keyserver.ubuntu.com` and `keys.openpgp.org`, and put the full fingerprint in the README and release notes.
- Never reuse a rehearsal key. The verifier's deny-list exists to refuse them.

## Rollback plan

| Stage | Action | Effect |
|---|---|---|
| Before upload | Delete the signed directory and bundle | Nothing external exists |
| Tag or branch pushed, not uploaded | **OWNER**: delete the tag or branch, then announce the correction if anyone may have fetched it | The source returns to private state |
| Uploaded, not published | Portal → **Drop** the deployment | Removed before publication |
| Published | Central never removes or modifies a published component. Publish a corrected 0.1.1, and add an advisory to the README and release notes naming the affected version and its digest. | 0.1.0 stays resolvable, so consumers move by pin |
| Consumer rollback | Restore the previous dependency or remove this one, then restart the JVM | The library keeps no persistent cache. Extracted copies belong to their process and are deleted at normal exit. |
| Private local install | `sh remove.sh <repo>` | Removes exactly the installed JAR and POM, and refuses if other files are present |
| Release key compromise | **OWNER**: publish the revocation certificate to the keyservers, sign a new version with a new key, and announce both fingerprints | Existing signatures can no longer be trusted |

## Native signing (deferred)

Owner decision, 2026-12-27: version 0.1.0 keeps the ad hoc signature and the loader's embedded digest check, and Developer ID signing is deferred. The release notes and `PLATFORM.md` state the resulting limitation. Follow-up: before support is expanded, evaluate Developer ID signing and end-to-end app packaging, keeping the integrity check. That evaluation also needs the downloaded-copy and external-consumer evidence listed in `PLATFORM.md`.

Changing the dylib's signature changes its bytes. That changes the packaged digest resource and the runtime JAR, which makes it a new candidate that needs the full functional qualification. Developer ID signing requires the Developer ID certificate, the Hardened Runtime and a secure timestamp. Notarization requires submitting a ZIP containing the signed dylib. A ticket cannot be stapled to a standalone binary or to a ZIP.

In the JAR channel the extracted library carries no quarantine, so Gatekeeper is not expected to assess it. Under library validation only Apple-signed code or code from the host's own team can load, so a Developer ID signature from another team would not help. What admits the library is the JDK launcher's `disable-library-validation` entitlement.
