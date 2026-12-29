import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import org.dynamisengine.npu.ComputePolicy;
import org.dynamisengine.npu.ModelArtifact;
import org.dynamisengine.npu.NpuException;
import org.dynamisengine.npu.NpuModel;
import org.dynamisengine.npu.NpuSession;
import org.dynamisengine.npu.ScalarType;
import org.dynamisengine.npu.Tensor;
import org.dynamisengine.npu.TensorView;
import org.dynamisengine.npu.TransferLedger;
import org.dynamisengine.npu.TransferLedger.Direction;
import org.dynamisengine.npu.TransferLedger.Route;

/**
 * Lesson 05: pass caller-owned native memory (the Java 25 Foreign Function and Memory API).
 *
 * <p>The input lives in a padded, strided layout: each 64-value row is followed by 16 unused
 * floats. The output is scattered into another padded layout. Sentinel bytes in every gap must
 * survive, and the transfer ledger shows what was copied. Every transfer is a copy.
 *
 * <p>Usage: {@code TensorMemory [fixture-dir]} (default {@code fixture}).
 */
public final class TensorMemory {
    static final byte SENTINEL = 0x5A;

    public static void main(String[] args) throws IOException {
        Path fixture = Path.of(args.length > 0 ? args[0] : "fixture");
        if (!Files.isRegularFile(fixture.resolve("x.f32")) || !Files.isDirectory(fixture.resolve("tiny-mlp.aimodel"))) {
            System.err.println("Fixture not found at " + fixture + " (see \"Get the test model\" in docs/Getting-Started.md)");
            System.exit(2);
        }
        // Check the input file before anything is loaded: exactly 1,024 finite float32 values.
        float[] x = finiteFloats(read(fixture, "x.f32", 16 * 64, Float.BYTES), "x.f32");
        ModelArtifact artifact = ModelArtifact.inspect(fixture.resolve("tiny-mlp.aimodel"));
        boolean ok = true;

        try (NpuModel model = artifact.prepare(ComputePolicy.CPU_ONLY);
             NpuSession session = model.openSession("main");
             Arena arena = Arena.ofConfined()) {          // the arena owns the memory below

            // Input: shape [1, 16, 64], row stride 80 floats, starting 16 bytes into the segment.
            // TensorView strides are in BYTES: element strides {1280, 80, 1} become {5120, 320, 4}.
            long inOffset = 16, inRow = 80 * 4;
            long[] inStrides = {16 * inRow, inRow, 4};
            MemorySegment in = arena.allocate(inOffset + 16 * inRow, 16).fill(SENTINEL);
            for (int r = 0; r < 16; r++)
                for (int c = 0; c < 64; c++)
                    in.set(ValueLayout.JAVA_FLOAT, inOffset + r * inRow + c * 4L, x[r * 64 + c]);
            TensorView inView = TensorView.of(in, ScalarType.FLOAT32, new long[] {1, 16, 64}, inStrides, inOffset);
            System.out.println("Input view: row-major " + inView.isRowMajor() + ", byte strides " + Arrays.toString(inView.byteStrides())
                    + ", dense " + inView.denseBytes() + " bytes inside a " + inView.extentBytes() + "-byte extent");
            System.out.println("A dense layout would use byte strides "
                    + Arrays.toString(TensorView.rowMajorByteStrides(ScalarType.FLOAT32, 1, 16, 64)));

            session.setInput("x", inView);   // gathers the 1,024 elements; your memory may change after this returns
            session.submit();
            session.await();

            // Output y: shape [1, 16, 32], row stride 40 floats, starting 8 bytes in; sentinels everywhere else.
            long outOffset = 8, outRow = 40 * 4;
            MemorySegment out = arena.allocate(outOffset + 16 * outRow + 8, 16).fill(SENTINEL);
            TensorView outView = TensorView.of(out, ScalarType.FLOAT32, new long[] {1, 16, 32}, new long[] {16 * outRow, outRow, 4}, outOffset);
            session.readOutput("y", outView);

            float[] heap = session.output("y").toFloatArray();  // the same result, copied to the Java heap
            int mismatches = 0, sentinelsDisturbed = 0;
            boolean[] covered = new boolean[(int) out.byteSize()];
            for (int r = 0; r < 16; r++)
                for (int c = 0; c < 32; c++) {
                    long at = outOffset + r * outRow + c * 4L;
                    if (Float.floatToRawIntBits(out.get(ValueLayout.JAVA_FLOAT, at)) != Float.floatToRawIntBits(heap[r * 32 + c])) mismatches++;
                    for (int b = 0; b < 4; b++) covered[(int) at + b] = true;
                }
            for (int i = 0; i < covered.length; i++)
                if (!covered[i] && out.get(ValueLayout.JAVA_BYTE, i) != SENTINEL) sentinelsDisturbed++;
            System.out.println("Output view: " + (16 * 32 - mismatches) + " of 512 values equal the heap copy bit for bit; "
                    + sentinelsDisturbed + " sentinel bytes disturbed");
            ok &= mismatches == 0 && sentinelsDisturbed == 0;

            // The ledger counts every movement the Java side made, per binding, direction and route.
            TransferLedger ledger = session.transferLedger();
            for (TransferLedger.Entry e : new TransferLedger.Entry[] {
                    ledger.entry("x", Direction.INPUT, Route.VIEW), ledger.entry("y", Direction.OUTPUT, Route.VIEW),
                    ledger.entry("y", Direction.OUTPUT, Route.TENSOR)}) {
                System.out.println("Ledger " + e.binding() + " " + e.direction() + " " + e.route() + ": completed " + e.completed()
                        + ", logical " + e.logicalBytes() + " B, extent " + e.accessibleExtentBytes() + " B, Java copied "
                        + e.javaBytesCopied() + " B, bridge copied " + e.bridgeBytesCopied() + " B, heap allocated "
                        + e.heapBytesAllocated() + " B, partial " + e.partialBytesCopied() + " B, interrupted " + e.interruptedCopies());
                ok &= e.completed() == 1 && e.partialBytesCopied() == 0 && e.interruptedCopies() == 0
                        && e.javaBytesCopied() == e.logicalBytes();
            }
            ok &= ledger.entry("x", Direction.INPUT, Route.VIEW).logicalBytes() == 4096
                    && ledger.entry("y", Direction.OUTPUT, Route.VIEW).logicalBytes() == 2048;
        }   // closing order: arena, session, model (reverse of opening)

        // A view over memory whose arena is already closed is refused before any native call.
        try (NpuModel model = artifact.prepare(ComputePolicy.CPU_ONLY); NpuSession session = model.openSession("main")) {
            MemorySegment gone;
            try (Arena shortLived = Arena.ofConfined()) {
                gone = shortLived.allocate(4096, 16);
            }
            try {
                session.setInput("x", TensorView.rowMajor(gone, ScalarType.FLOAT32, 1, 16, 64));
                System.out.println("View over closed memory: accepted (unexpected)");
                ok = false;
            } catch (NpuException e) {
                System.out.println("View over closed memory: refused with " + e.code());
                ok &= e.code() == NpuException.Code.INVALID_ARGUMENT;
            }
        }
        if (!ok) {
            System.err.println("FAIL: a memory check did not pass");
            System.exit(1);
        }
        System.out.println("PASS: strided input and output, sentinels intact, every copy accounted for");
    }

    /** Reads a fixture file that must hold exactly {@code count} values of {@code width} bytes: no more, no fewer, no partial value. */
    static byte[] read(Path fixture, String name, int count, int width) throws IOException {
        Path file = fixture.resolve(name);
        if (!Files.isRegularFile(file)) reject(name + " is missing");
        byte[] raw = Files.readAllBytes(file);
        if (raw.length != count * width) reject(name + " holds " + raw.length + " bytes, not " + count * width + " (" + count + " values)");
        return raw;
    }

    static float[] finiteFloats(byte[] raw, String name) {
        float[] out = new float[raw.length / Float.BYTES];
        ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(out);
        for (int i = 0; i < out.length; i++) if (!Float.isFinite(out[i])) reject(name + " value " + i + " is " + out[i]);
        return out;
    }

    static void reject(String why) {
        System.err.println("Fixture rejected: " + why + " (see \"Get the test model\" in docs/Getting-Started.md)");
        System.exit(2);
    }
}
