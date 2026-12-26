package org.dynamisengine.npu;

import java.nio.file.Path;
import java.util.List;
import java.util.Objects;

/**
 * The native bridge this runtime loaded and verified.
 *
 * @param path         the library file, resolved; the bridge reported this same image as itself
 * @param sha256       the file's SHA-256, computed before it was opened and again after
 * @param digestPinned whether the digest was checked against an expected value (always for the
 *                     packaged library; for a {@code dynamisnpu.native.library} override only
 *                     when {@code dynamisnpu.native.library.sha256} is set)
 * @param source       {@code "resource"} (extracted from this jar) or {@code "property"}
 * @param abi          the negotiated ABI version
 * @param features     the library's feature bits
 * @param featureNames the library's feature names
 */
public record BridgeIdentity(Path path, String sha256, boolean digestPinned, String source, int abi, long features,
                             List<String> featureNames) {

    public BridgeIdentity {
        Objects.requireNonNull(path, "path");
        Objects.requireNonNull(sha256, "sha256");
        Objects.requireNonNull(source, "source");
        featureNames = List.copyOf(featureNames);
    }
}
