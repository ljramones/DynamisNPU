package org.dynamisengine.npu;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.security.DigestInputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;

/** Content identity before preparation. Keep the supplied artifact immutable throughout use. */
public final class ModelArtifact {
    private final Path path;
    private final String sha256;

    private ModelArtifact(Path path, String sha256) {
        this.path = path;
        this.sha256 = sha256;
    }

    public String sha256() { return sha256; }

    public static ModelArtifact inspect(Path source) {
        Path path = source.toAbsolutePath().normalize();
        try {
            if (!Files.isDirectory(path, LinkOption.NOFOLLOW_LINKS)) {
                throw new IOException("expected a model package directory");
            }
            MessageDigest digest = digest();
            try (var entries = Files.walk(path)) {
                var files = entries.filter(p -> !Files.isDirectory(p, LinkOption.NOFOLLOW_LINKS)).sorted().toList();
                if (files.isEmpty()) throw new IOException("empty package");
                for (Path file : files) {
                    if (!Files.isRegularFile(file, LinkOption.NOFOLLOW_LINKS)) throw new IOException("non-regular member");
                    String row = path.relativize(file) + "\0" + hash(file) + "\n";
                    digest.update(row.getBytes(StandardCharsets.UTF_8));
                }
            }
            return new ModelArtifact(path, HexFormat.of().formatHex(digest.digest()));
        } catch (IOException | java.io.UncheckedIOException e) {
            throw new NpuException(NpuException.Code.LOAD_FAILED, "cannot inspect model package", e);
        }
    }

    /** Opens the verified package with the caller's explicit policy. */
    public NpuModel prepare(ComputePolicy policy) {
        if (!policy.isEnforceable()) throw new NpuException(NpuException.Code.POLICY_REFUSED, policy.id());
        if (!sha256.equals(inspect(path).sha256)) throw new NpuException(NpuException.Code.LOAD_FAILED, "artifact changed");
        return NpuRuntime.load(path, policy, sha256, policy);
    }

    /** Explicitly authorizes CPU-only execution for an otherwise unenforceable GPU exclusion. */
    public NpuModel prepareCpuOnlyAlternative(ComputePolicy request) {
        if (request != ComputePolicy.EXCLUDE_GPU) {
            throw new NpuException(NpuException.Code.POLICY_REFUSED, "CPU alternative requires an explicit GPU exclusion");
        }
        if (!sha256.equals(inspect(path).sha256)) throw new NpuException(NpuException.Code.LOAD_FAILED, "artifact changed");
        return NpuRuntime.load(path, ComputePolicy.CPU_ONLY, sha256, request);
    }

    static MessageDigest digest() {
        try { return MessageDigest.getInstance("SHA-256"); }
        catch (NoSuchAlgorithmException e) { throw new AssertionError(e); }
    }

    static String hash(Path file) throws IOException {
        MessageDigest digest = digest();
        try (InputStream input = new DigestInputStream(Files.newInputStream(file), digest)) {
            input.transferTo(OutputStream.nullOutputStream());
        }
        return HexFormat.of().formatHex(digest.digest());
    }
}
