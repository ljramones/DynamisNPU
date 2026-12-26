package org.dynamisengine.npu;

import static org.assertj.core.api.Assertions.assertThat;
import static org.dynamisengine.npu.TransportFixtures.canariesIntact;
import static org.dynamisengine.npu.TransportFixtures.canarySegment;
import static org.dynamisengine.npu.TransportFixtures.covered;
import static org.dynamisengine.npu.TransportFixtures.detect;
import static org.dynamisengine.npu.TransportFixtures.gathered;
import static org.dynamisengine.npu.TransportFixtures.placed;
import static org.dynamisengine.npu.TransportFixtures.referenceOffsets;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.dynamisengine.npu.TransferLedger.Direction;
import org.dynamisengine.npu.TransferLedger.Route;
import org.dynamisengine.npu.TransportFixtures.Verdict;
import org.dynamisengine.npu.internal.Json;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * N2.2 and N2.4 on the real model with the production library, Core AI CPU-only: the tiny-mlp
 * profile (x float32 [1,16,64] in; y float32 [1,16,32] and top int32 [1,16,1] out) through strided
 * caller views.
 *
 * <p>A dense run gives the reference outputs. The same input bytes in padded, transposed and offset
 * caller layouts must give bit-identical outputs, so the same bytes reached the model. Outputs read
 * into strided caller views must equal the heap copies bit for bit, with every byte outside the
 * elements untouched.
 */
@Tag("model-call")
class RealStorageTransportTest {

    static final byte CANARY = (byte) 0x5A;

    @BeforeAll
    static void bridge() {
        Fixture.assumeBridge();
    }

    record Layout(String id, long[] shape, long[] byteStrides, long offset, long segmentBytes) {
    }

    /** Caller layouts for x [1,16,64]: offset dense, transposed last two axes, padded rows. */
    static List<Layout> inputLayouts() {
        long[] x = Fixture.X_SHAPE;
        return List.of(
                new Layout("dense at offset 64", x, TensorView.rowMajorByteStrides(ScalarType.FLOAT32, x), 64, 64 + 4096),
                new Layout("last two axes transposed", x, new long[] {4096, 4, 64}, 0, 4096),
                new Layout("padded rows (80 floats) at offset 16", x, new long[] {16 * 80 * 4, 80 * 4, 4}, 16,
                        16 + 16 * 80 * 4));
    }

    static List<Layout> outputLayouts(long[] shape, int width) {
        long rows = shape[1];
        long cols = shape[2];
        return List.of(
                new Layout("dense at offset 32", shape, TensorView.rowMajorByteStrides(
                        width == 4 && cols == 1 ? ScalarType.INT32 : ScalarType.FLOAT32, shape), 32,
                        32 + rows * cols * width),
                new Layout("transposed", shape, new long[] {rows * cols * width, width, rows * width}, 0,
                        rows * cols * width),
                new Layout("padded", shape, new long[] {rows * (cols + 3) * width, (cols + 3) * width, width}, 8,
                        8 + rows * (cols + 3) * width));
    }

    static TensorView placedView(Arena arena, Layout l, ScalarType type, byte[] dense) {
        long[] offsets = referenceOffsets(l.shape(), l.byteStrides(), l.offset());
        byte[] storage = placed(dense, type.byteSize(), offsets, l.segmentBytes(), CANARY);
        MemorySegment s = arena.allocate(storage.length, 16);
        MemorySegment.copy(storage, 0, s, ValueLayout.JAVA_BYTE, 0, storage.length);
        return TensorView.of(s, type, l.shape(), l.byteStrides(), l.offset());
    }

    @Test
    void stridedCallerViewsCarryExactlyTheBytesTheDenseRunCarries() {
        List<String> evidence = new ArrayList<>();
        try (NpuModel model = NpuRuntime.load(Fixture.asset(), ComputePolicy.CPU_ONLY);
             NpuSession session = model.openSession("main"); Arena arena = Arena.ofConfined()) {
            Map<String, Tensor> reference = session.run(Map.of("x", Fixture.x()));
            byte[] y = reference.get("y").bytes();
            byte[] top = reference.get("top").bytes();
            byte[] x = Fixture.x().bytes();
            for (Layout in : inputLayouts()) {
                session.setInput("x", placedView(arena, in, ScalarType.FLOAT32, x));
                session.submit();
                session.await();
                Verdict vy = detect("input " + in.id() + " / y", y, session.output("y").bytes(), Fixture.Y_SHAPE, 4);
                Verdict vt = detect("input " + in.id() + " / top", top, session.output("top").bytes(), Fixture.TOP_SHAPE, 4);
                evidence.add(vy.line());
                evidence.add(vt.line());
                assertThat(vy.equal()).as(vy.line()).isTrue();
                assertThat(vt.equal()).as(vt.line()).isTrue();
                for (Map.Entry<String, byte[]> out : Map.of("y", y, "top", top).entrySet()) {
                    long[] shape = out.getKey().equals("y") ? Fixture.Y_SHAPE : Fixture.TOP_SHAPE;
                    ScalarType type = out.getKey().equals("y") ? ScalarType.FLOAT32 : ScalarType.INT32;
                    for (Layout o : outputLayouts(shape, 4)) {
                        MemorySegment seg = canarySegment(arena, o.segmentBytes(), CANARY);
                        session.readOutput(out.getKey(), TensorView.of(seg, type, shape, o.byteStrides(), o.offset()));
                        byte[] after = seg.toArray(ValueLayout.JAVA_BYTE);
                        long[] offsets = referenceOffsets(shape, o.byteStrides(), o.offset());
                        Verdict v = detect("input " + in.id() + " / " + out.getKey() + " into " + o.id(), out.getValue(),
                                gathered(after, 4, offsets), shape, 4);
                        boolean canaries = canariesIntact(after, covered(after.length, 4, offsets), CANARY);
                        evidence.add(v.line() + "\tcanaries " + (canaries ? "INTACT" : "DISTURBED"));
                        assertThat(v.equal()).as(v.line()).isTrue();
                        assertThat(canaries).isTrue();
                    }
                }
            }
        }
        TransportFixtures.evidence("n2-2-real-model-transport.tsv", evidence);
    }

    @Test
    void theRealModelsLedgerAndReportReconcile() {
        try (NpuModel model = NpuRuntime.load(Fixture.asset(), ComputePolicy.CPU_ONLY);
             NpuSession session = model.openSession("main"); Arena arena = Arena.ofConfined()) {
            Layout transposed = inputLayouts().get(1);
            session.setInput("x", placedView(arena, transposed, ScalarType.FLOAT32, Fixture.x().bytes()));
            session.submit();
            session.await();
            MemorySegment y = arena.allocate(2048, 16);
            session.readOutput("y", TensorView.rowMajor(y, ScalarType.FLOAT32, Fixture.Y_SHAPE));
            Tensor top = session.output("top");
            assertThat(top.byteCount()).isEqualTo(64);

            // Expectations computed here: the transposed view's extent by enumeration, the temporaries
            // from the binding names and ranks.
            long extent = TransportFixtures.referenceExtent(transposed.shape(), transposed.byteStrides(),
                    transposed.offset(), 4);
            TransferLedger ledger = session.transferLedger();
            assertThat(ledger.entry("x", Direction.INPUT, Route.VIEW)).isEqualTo(new TransferLedger.Entry("x",
                    Direction.INPUT, Route.VIEW, 0, 1, 1, 4096, extent, 4096,
                    LedgerLifetimeTest.inputTemporaries("x", transposed.shape().length), 4096, 0, 4096, 0, 0));
            assertThat(ledger.entry("y", Direction.OUTPUT, Route.VIEW)).isEqualTo(new TransferLedger.Entry("y",
                    Direction.OUTPUT, Route.VIEW, 0, 1, 1, 2048, 2048, 2048, LedgerLifetimeTest.outputTemporaries("y"),
                    2048, 0, 2048, 0, 0));
            assertThat(ledger.entry("top", Direction.OUTPUT, Route.TENSOR)).isEqualTo(new TransferLedger.Entry("top",
                    Direction.OUTPUT, Route.TENSOR, 0, 1, 1, 64, 64, 64, LedgerLifetimeTest.outputTemporaries("top"),
                    64, 64, 64, 0, 0));

            Map<String, Object> report = Json.parseObject(session.reportJson());
            TransportFixtures.evidence("n2-4-real-model-report.json", List.of(Json.write(report)));
            assertThat(LedgerLifetimeTest.num(report, "input_writes")).isEqualTo(1);
            assertThat(LedgerLifetimeTest.num(report, "input_bytes_copied")).isEqualTo(4096);
            assertThat(LedgerLifetimeTest.num(report, "output_reads")).isEqualTo(2);
            assertThat(LedgerLifetimeTest.num(report, "output_bytes_copied")).isEqualTo(2048 + 64);
            assertThat(LedgerLifetimeTest.at(report, "inputs", "x", "storage_owner")).isEqualTo("bridge");
            assertThat(LedgerLifetimeTest.num(report, "input_storage_allocations")).isEqualTo(1);
            assertThat(LedgerLifetimeTest.num(report, "input_storage_allocations_discarded")).isZero();
            assertThat(LedgerLifetimeTest.num(report, "input_storage_bytes_allocated"))
                    .isEqualTo(LedgerLifetimeTest.num(report, "inputs", "x", "native_storage_bytes"));
            assertThat(LedgerLifetimeTest.num(report, "inputs", "x", "layout_extent_bytes"))
                    .isLessThanOrEqualTo(LedgerLifetimeTest.num(report, "inputs", "x", "native_storage_bytes"));
            assertThat(LedgerLifetimeTest.at(report, "outputs", "y", "storage_owner")).isEqualTo("runtime");
            assertThat(LedgerLifetimeTest.num(report, "outputs", "top", "bytes")).isEqualTo(64);
            assertThat(Json.parseObject(model.reportJson()).get("observed_placement")).as("placement is never inferred")
                    .isEqualTo("unknown");
        }
    }
}
