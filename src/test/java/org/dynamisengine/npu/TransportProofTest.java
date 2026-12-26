package org.dynamisengine.npu;

import static org.assertj.core.api.Assertions.assertThat;
import static org.dynamisengine.npu.TransportFixtures.canariesIntact;
import static org.dynamisengine.npu.TransportFixtures.canarySegment;
import static org.dynamisengine.npu.TransportFixtures.coded;
import static org.dynamisengine.npu.TransportFixtures.covered;
import static org.dynamisengine.npu.TransportFixtures.detect;
import static org.dynamisengine.npu.TransportFixtures.gathered;
import static org.dynamisengine.npu.TransportFixtures.placed;
import static org.dynamisengine.npu.TransportFixtures.referenceOffsets;
import static org.dynamisengine.npu.TransportFixtures.times;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import org.dynamisengine.npu.TransportFixtures.Verdict;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

/**
 * N2.2: exact transport, proven independently of inference, through the real Java, FFM, C and
 * Swift path of the test-hook library. Synthetic transport models load no Core AI model and do no
 * arithmetic; their NDArrays are real Core AI storage with chosen strides.
 *
 * <p>Inputs: the bytes the bridge left in the input NDArray are inspected before any run, both raw
 * (at offsets computed here from coordinates) and element by element through Core AI's own
 * addressing. Outputs: independently laid-out storage is injected, and the Java result is checked.
 * Round trips combine both. Every comparison is bitwise; nothing is tolerated. Fault controls plant
 * each class of transfer defect in the real path and show the same detectors report it.
 */
@Tag("test-hooks")
class TransportProofTest {

    /** The Java-side canary; the native transport model fills fresh storage with TestHooks.CANARY. */
    static final byte JAVA_CANARY = (byte) 0x5A;

    @BeforeAll
    static void bridge() {
        Fixture.assumeBridge();
        assertThat(NpuRuntime.libraryIdentity().features() & NativeBridge.FEATURE_TEST_HOOKS)
                .as("this class needs the test-hook library").isNotZero();
    }

    @AfterEach
    void nothingLeaks() {
        assertThat(TestHooks.clearFaults()).as("planted faults left unapplied").isZero();
        assertThat(TestHooks.census()).as("{live handles, leases}").containsExactly(0, 0);
    }

    // ---- transport model specs --------------------------------------------------------------

    static String binding(String name, ScalarType type, long[] shape, long[] elementStrides, String from) {
        StringBuilder b = new StringBuilder("{\"name\":\"").append(name).append("\",\"type\":").append(type.code())
                .append(",\"shape\":").append(Arrays.toString(shape));
        if (elementStrides != null) {
            b.append(",\"strides\":").append(Arrays.toString(elementStrides));
        }
        if (from != null) {
            b.append(",\"from\":\"").append(from).append('"');
        }
        return b.append('}').toString();
    }

    static String spec(List<String> inputs, List<String> outputs) {
        return "{\"inputs\":[" + String.join(",", inputs) + "],\"outputs\":[" + String.join(",", outputs) + "]}";
    }

    /** One layout case: a shape, the native element strides (null: Core AI's default), and a Java view layout. */
    record Case(String id, ScalarType type, long[] shape, long[] nativeStrides, long[] javaByteStrides,
                long javaOffset, long javaSegmentBytes, byte[] values) {

        int width() {
            return type.byteSize();
        }

        byte[] dense() {
            return values != null ? values : coded(type, shape, 0x3E);
        }

        long[] javaStrides() {
            return javaByteStrides != null ? javaByteStrides : TensorView.rowMajorByteStrides(type, shape);
        }

        long javaBytes() {
            return javaSegmentBytes > 0 ? javaSegmentBytes : TransportFixtures.count(shape) * width();
        }

        @Override
        public String toString() {
            return id;
        }
    }

    static Stream<Case> cases() {
        int[] floatBoundaries = {
            0x00000000, 0x80000000, 0x7F800000, 0xFF800000, // +0, -0, +inf, -inf
            0x00000001, 0x007FFFFF, 0x00800000, 0x7F7FFFFF, // min/max subnormal, min normal, max
            0xFF7FFFFF, 0x7FC00000, 0x7FC12345, 0x7F812345, // -max, quiet NaN, quiet NaN payload, signaling NaN payload
            0xFFC00001, 0xFF812345, 0x3F800000, 0xBF800000  // negative NaNs, +1, -1
        };
        int[] intExtremes = {Integer.MIN_VALUE, Integer.MAX_VALUE, 0, -1, 1, 0x80000001, 0x7FFFFFFE, 0x00010000};
        return Stream.of(
                new Case("dense asymmetric rank 3", ScalarType.FLOAT32, new long[] {2, 3, 5}, null, null, 0, 0, null),
                new Case("native padded rows [3,5] strides [8,1]", ScalarType.FLOAT32, new long[] {3, 5},
                        new long[] {8, 1}, null, 0, 0, null),
                new Case("native transposed [3,5] strides [1,3]", ScalarType.FLOAT32, new long[] {3, 5},
                        new long[] {1, 3}, null, 0, 0, null),
                new Case("native rank-3 permuted int32 [2,3,4] strides [1,2,6]", ScalarType.INT32, new long[] {2, 3, 4},
                        new long[] {1, 2, 6}, null, 0, 0, null),
                new Case("unit dimensions [1,4,1,3], Java unit strides arbitrary", ScalarType.FLOAT32, new long[] {1, 4, 1, 3},
                        null, new long[] {4000, 12, 31108, 4}, 0, 48, null),
                new Case("Java offset 16, transposed with padding; native padded [6,1]", ScalarType.FLOAT32,
                        new long[] {3, 5}, new long[] {6, 1}, new long[] {4, 16}, 16, 112, null),
                new Case("Java padded rows [3,5] byte strides [32,4] offset 8", ScalarType.INT32, new long[] {3, 5},
                        null, new long[] {32, 4}, 8, 120, null),
                new Case("int32 extremes [2,4]", ScalarType.INT32, new long[] {2, 4}, null, null, 0, 0,
                        TransportFixtures.ints(intExtremes)),
                new Case("float32 boundaries and NaN payloads [4,4], native transposed", ScalarType.FLOAT32,
                        new long[] {4, 4}, new long[] {1, 4}, null, 0, 0, TransportFixtures.floatBits(floatBoundaries)),
                new Case("tiny-mlp profile x float32 [1,16,64]", ScalarType.FLOAT32, new long[] {1, 16, 64}, null, null, 0,
                        0, null),
                new Case("tiny-mlp profile top int32 [1,16,1]", ScalarType.INT32, new long[] {1, 16, 1}, null, null, 0, 0,
                        null));
    }

    /** Builds the caller's view: the dense values placed at independently computed offsets in a canary segment. */
    static TensorView sourceView(Arena arena, Case c) {
        long[] offsets = referenceOffsets(c.shape(), c.javaStrides(), c.javaOffset());
        byte[] storage = placed(c.dense(), c.width(), offsets, c.javaBytes(), JAVA_CANARY);
        MemorySegment segment = arena.allocate(Math.max(1, storage.length), 16).asSlice(0, storage.length);
        MemorySegment.copy(storage, 0, segment, ValueLayout.JAVA_BYTE, 0, storage.length);
        return TensorView.of(segment, c.type(), c.shape(), c.javaStrides(), c.javaOffset());
    }

    // ---- input proof ----------------------------------------------------------------------------

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    void inputBytesReachTheNamedNativeStorageExactly(Case c) {
        String spec = spec(List.of(binding("a", c.type(), c.shape(), c.nativeStrides(), null)),
                List.of(binding("b", c.type(), c.shape(), null, "a")));
        List<String> evidence = new ArrayList<>();
        try (NpuModel model = TestHooks.transportModel(spec); NpuSession session = model.openSession("main");
             Arena arena = Arena.ofConfined()) {
            TensorView view = sourceView(arena, c);
            byte[] callerBefore = view.segment().toArray(ValueLayout.JAVA_BYTE);
            session.setInput("a", view);

            TestHooks.InputStorage storage = TestHooks.inputStorage(session, "a");
            assertThat(storage.interleaved()).isFalse();
            if (c.nativeStrides() != null) {
                assertThat(storage.elementStrides()).as("native storage has the requested strides")
                        .containsExactly(c.nativeStrides());
            }
            long[] offsets = referenceOffsets(c.shape(), times(storage.elementStrides(), c.width()), 0);
            Verdict raw = detect(c.id() + " / native raw storage at reference offsets", c.dense(),
                    gathered(storage.bytes(), c.width(), offsets), c.shape(), c.width());
            boolean canaries = canariesIntact(storage.bytes(), covered(storage.bytes().length, c.width(), offsets),
                    TestHooks.CANARY);
            evidence.add(raw.line());
            evidence.add(c.id() + " / native padding canaries\t" + (canaries ? "INTACT" : "DISTURBED") + "\tstorage="
                    + storage.bytes().length + " strides(elements)=" + Arrays.toString(storage.elementStrides()));
            assertThat(raw.equal()).as(raw.line()).isTrue();
            assertThat(canaries).as("bytes outside the elements keep the native canary").isTrue();

            // The second independent reading: Core AI's own element addressing. If the observer cannot
            // run, the raw-storage reading above still stands, and this proof is recorded UNVERIFIED.
            String addressing = c.id() + " / Core AI element addressing";
            if (c.shape().length >= 1 && c.shape().length <= 4) {
                byte[] logicalBytes = null;
                try {
                    logicalBytes = TestHooks.inputLogical(session, "a", c.dense().length);
                } catch (NpuException e) {
                    evidence.add(addressing + "\tUNVERIFIED\tobserver failed: " + e.code() + " " + e.getMessage());
                }
                if (logicalBytes != null) {
                    Verdict logical = detect(addressing, c.dense(), logicalBytes, c.shape(), c.width());
                    evidence.add(logical.line());
                    assertThat(logical.equal()).as(logical.line()).isTrue();
                }
            } else {
                evidence.add(addressing + "\tUNVERIFIED\trank " + c.shape().length + " is outside the observer's 1 to 4");
            }
            assertThat(view.segment().toArray(ValueLayout.JAVA_BYTE)).as("the caller's memory is only read")
                    .isEqualTo(callerBefore);
        }
        TransportFixtures.evidence("n2-2-input-proof.tsv", evidence);
    }

    // ---- output proof ---------------------------------------------------------------------------

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    void injectedOutputStorageReachesTheJavaViewExactly(Case c) {
        String spec = spec(List.of(binding("a", ScalarType.FLOAT32, new long[] {1}, null, null)),
                List.of(binding("b", c.type(), c.shape(), null, null)));
        List<String> evidence = new ArrayList<>();
        try (NpuModel model = TestHooks.transportModel(spec); NpuSession session = model.openSession("main");
             Arena arena = Arena.ofConfined()) {
            TestHooks.ArrayLayout layout = TestHooks.arrayLayout(c.type().code(), c.shape(), c.nativeStrides());
            long[] nativeOffsets = referenceOffsets(c.shape(), times(layout.elementStrides(), c.width()), 0);
            byte[] nativeStorage = placed(c.dense(), c.width(), nativeOffsets, layout.storageBytes(), TestHooks.CANARY);
            TestHooks.injectOutput(model, "b", c.type().code(), c.shape(), c.nativeStrides(), 0, 0, nativeStorage);
            session.setInput("a", Tensor.ofFloat32(new long[] {1}, new float[] {0}));
            session.submit();
            session.await();

            MemorySegment segment = canarySegment(arena, c.javaBytes(), JAVA_CANARY);
            TensorView destination = TensorView.of(segment, c.type(), c.shape(), c.javaStrides(), c.javaOffset());
            session.readOutput("b", destination);
            byte[] after = segment.toArray(ValueLayout.JAVA_BYTE);
            long[] javaOffsets = referenceOffsets(c.shape(), c.javaStrides(), c.javaOffset());
            Verdict view = detect(c.id() + " / Java view at reference offsets", c.dense(),
                    gathered(after, c.width(), javaOffsets), c.shape(), c.width());
            boolean canaries = canariesIntact(after, covered(after.length, c.width(), javaOffsets), JAVA_CANARY);
            Verdict tensor = detect(c.id() + " / heap Tensor", c.dense(), session.output("b").bytes(), c.shape(),
                    c.width());
            evidence.add(view.line());
            evidence.add(c.id() + " / Java padding canaries\t" + (canaries ? "INTACT" : "DISTURBED"));
            evidence.add(tensor.line());
            assertThat(view.equal()).as(view.line()).isTrue();
            assertThat(canaries).as("bytes outside the view's elements are untouched").isTrue();
            assertThat(tensor.equal()).as(tensor.line()).isTrue();
        }
        TransportFixtures.evidence("n2-2-output-proof.tsv", evidence);
    }

    // ---- combined round trip ----------------------------------------------------------------------

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    void roundTripThroughDifferentlyStridedNativeStorage(Case c) {
        // The output's native strides differ from the input's: transposed when the input is not.
        long[] outStrides = c.shape().length == 2 && c.nativeStrides() == null
                ? new long[] {1, c.shape()[0]} : null;
        String spec = spec(List.of(binding("a", c.type(), c.shape(), c.nativeStrides(), null)),
                List.of(binding("b", c.type(), c.shape(), outStrides, "a")));
        try (NpuModel model = TestHooks.transportModel(spec); NpuSession session = model.openSession("main");
             Arena arena = Arena.ofConfined()) {
            session.setInput("a", sourceView(arena, c));
            session.submit();
            session.await();
            MemorySegment segment = canarySegment(arena, c.javaBytes(), JAVA_CANARY);
            session.readOutput("b", TensorView.of(segment, c.type(), c.shape(), c.javaStrides(), c.javaOffset()));
            long[] javaOffsets = referenceOffsets(c.shape(), c.javaStrides(), c.javaOffset());
            Verdict v = detect(c.id() + " / round trip", c.dense(),
                    gathered(segment.toArray(ValueLayout.JAVA_BYTE), c.width(), javaOffsets), c.shape(), c.width());
            TransportFixtures.evidence("n2-2-round-trip.tsv", List.of(v.line()));
            assertThat(v.equal()).as(v.line()).isTrue();
        }
    }

    // ---- distinct equal-shaped bindings, permuted order ------------------------------------------

    @Test
    void equalShapedBindingsKeepTheirOwnBytesInAnyOrder() {
        long[] shape = {4, 6};
        String spec = spec(
                List.of(binding("a", ScalarType.FLOAT32, shape, null, null),
                        binding("b", ScalarType.FLOAT32, shape, new long[] {1, 4}, null),
                        binding("c", ScalarType.FLOAT32, shape, new long[] {8, 1}, null)),
                List.of(binding("p", ScalarType.FLOAT32, shape, null, "c"),
                        binding("q", ScalarType.FLOAT32, shape, new long[] {1, 4}, "a"),
                        binding("r", ScalarType.FLOAT32, shape, null, "b")));
        Map<String, Integer> tags = Map.of("a", 0x3D, "b", 0x3E, "c", 0x3F);
        List<String> evidence = new ArrayList<>();
        try (NpuModel model = TestHooks.transportModel(spec); NpuSession session = model.openSession("main");
             Arena arena = Arena.ofConfined()) {
            for (String name : List.of("c", "a", "b")) {   // not the declaration order
                MemorySegment s = arena.allocate(96, 16);
                MemorySegment.copy(coded(ScalarType.FLOAT32, shape, tags.get(name)), 0, s, ValueLayout.JAVA_BYTE, 0, 96);
                session.setInput(name, TensorView.rowMajor(s, ScalarType.FLOAT32, shape));
            }
            for (String name : List.of("a", "b", "c")) {
                TestHooks.InputStorage st = TestHooks.inputStorage(session, name);
                long[] offsets = referenceOffsets(shape, times(st.elementStrides(), 4), 0);
                Verdict v = detect("binding " + name + " native storage", coded(ScalarType.FLOAT32, shape, tags.get(name)),
                        gathered(st.bytes(), 4, offsets), shape, 4);
                evidence.add(v.line());
                assertThat(v.equal()).as(v.line()).isTrue();
            }
            session.submit();
            session.await();
            Map<String, String> from = Map.of("p", "c", "q", "a", "r", "b");
            for (String out : List.of("r", "p", "q")) {
                Verdict v = detect("output " + out + " carries " + from.get(out),
                        coded(ScalarType.FLOAT32, shape, tags.get(from.get(out))), session.output(out).bytes(), shape, 4);
                evidence.add(v.line());
                assertThat(v.equal()).as(v.line()).isTrue();
            }
        }
        TransportFixtures.evidence("n2-2-bindings.tsv", evidence);
    }

    // ---- fault controls: the detectors detect --------------------------------------------------------

    record FaultResult(String fault, Verdict control, Verdict planted) {
        String line() {
            return fault + "\tcontrol=" + (control.equal() ? "EQUAL" : "MISMATCH") + "\tplanted="
                    + (planted.equal() ? "EQUAL (NOT DETECTED)" : "MISMATCH (detected)") + "\t" + planted.line();
        }
    }

    static final long[] FAULT_SHAPE = {3, 5};

    /** Sets input "a" ([3,5] float32, coordinate-coded, native default strides) and returns the input detector's verdict. */
    static Verdict inputTrial(String what, Integer fault) {
        String spec = spec(List.of(binding("a", ScalarType.FLOAT32, FAULT_SHAPE, null, null)),
                List.of(binding("b", ScalarType.FLOAT32, FAULT_SHAPE, null, "a")));
        byte[] dense = coded(ScalarType.FLOAT32, FAULT_SHAPE, 0x3E);
        try (NpuModel model = TestHooks.transportModel(spec); NpuSession session = model.openSession("main");
             Arena arena = Arena.ofConfined()) {
            MemorySegment s = arena.allocate(dense.length, 16);
            MemorySegment.copy(dense, 0, s, ValueLayout.JAVA_BYTE, 0, dense.length);
            if (fault != null) {
                TestHooks.plantFault(fault, TestHooks.FAULT_INPUT, "a", null);
            }
            session.setInput("a", TensorView.rowMajor(s, ScalarType.FLOAT32, FAULT_SHAPE));
            TestHooks.InputStorage st = TestHooks.inputStorage(session, "a");
            long[] offsets = referenceOffsets(FAULT_SHAPE, times(st.elementStrides(), 4), 0);
            return detect(what, dense, gathered(st.bytes(), 4, offsets), FAULT_SHAPE, 4);
        }
    }

    /** Injects output "b" ([3,5] float32, native padded [8,1]) and returns the Java view detector's verdict. */
    static Verdict outputTrial(String what, Integer fault) {
        String spec = spec(List.of(binding("a", ScalarType.FLOAT32, new long[] {1}, null, null)),
                List.of(binding("b", ScalarType.FLOAT32, FAULT_SHAPE, null, null)));
        byte[] dense = coded(ScalarType.FLOAT32, FAULT_SHAPE, 0x3F);
        long[] nativeStrides = {8, 1};
        try (NpuModel model = TestHooks.transportModel(spec); NpuSession session = model.openSession("main");
             Arena arena = Arena.ofConfined()) {
            TestHooks.ArrayLayout layout = TestHooks.arrayLayout(ScalarType.FLOAT32.code(), FAULT_SHAPE, nativeStrides);
            byte[] storage = placed(dense, 4, referenceOffsets(FAULT_SHAPE, times(layout.elementStrides(), 4), 0),
                    layout.storageBytes(), TestHooks.CANARY);
            TestHooks.injectOutput(model, "b", ScalarType.FLOAT32.code(), FAULT_SHAPE, nativeStrides, 0, 0, storage);
            session.setInput("a", Tensor.ofFloat32(new long[] {1}, new float[] {0}));
            session.submit();
            session.await();
            if (fault != null) {
                TestHooks.plantFault(fault, TestHooks.FAULT_OUTPUT, "b", null);
            }
            MemorySegment segment = canarySegment(arena, 60, JAVA_CANARY);
            session.readOutput("b", TensorView.rowMajor(segment, ScalarType.FLOAT32, FAULT_SHAPE));
            return detect(what, dense, segment.toArray(ValueLayout.JAVA_BYTE), FAULT_SHAPE, 4);
        }
    }

    /** Two equal-shaped inputs, each copied to its own output; returns the verdict for output "p" (from "a"). */
    static Verdict bindingTrial(String what, boolean inputFault, boolean outputFault) {
        String spec = spec(List.of(binding("a", ScalarType.FLOAT32, FAULT_SHAPE, null, null),
                        binding("w", ScalarType.FLOAT32, FAULT_SHAPE, null, null)),
                List.of(binding("p", ScalarType.FLOAT32, FAULT_SHAPE, null, "a"),
                        binding("q", ScalarType.FLOAT32, FAULT_SHAPE, null, "w")));
        byte[] a = coded(ScalarType.FLOAT32, FAULT_SHAPE, 0x3D);
        byte[] w = coded(ScalarType.FLOAT32, FAULT_SHAPE, 0x3F);
        try (NpuModel model = TestHooks.transportModel(spec); NpuSession session = model.openSession("main")) {
            if (inputFault) {
                TestHooks.plantFault(TestHooks.FAULT_BINDING, TestHooks.FAULT_INPUT, "a", "w");
            }
            if (outputFault) {
                TestHooks.swapNextOutputs(model, "p", "q");
            }
            Map<String, Tensor> out = session.run(Map.of("a", Tensor.of(ScalarType.FLOAT32, FAULT_SHAPE, a),
                    "w", Tensor.of(ScalarType.FLOAT32, FAULT_SHAPE, w)));
            return detect(what, a, out.get("p").bytes(), FAULT_SHAPE, 4);
        }
    }

    @Test
    void everyPlantedFaultIsDetectedAndEveryControlPasses() {
        Map<Integer, String> kinds = Map.of(TestHooks.FAULT_AXIS, "axis", TestHooks.FAULT_STRIDE_UNIT, "stride-unit",
                TestHooks.FAULT_BYTE_ORDER, "byte-order", TestHooks.FAULT_OFFSET, "offset",
                TestHooks.FAULT_TRUNCATION, "truncation");
        List<FaultResult> results = new ArrayList<>();
        for (int kind : kinds.keySet().stream().sorted().toList()) {
            String name = kinds.get(kind);
            results.add(new FaultResult("input " + name, inputTrial("input control (" + name + ")", null),
                    inputTrial("input " + name, kind)));
            results.add(new FaultResult("output " + name, outputTrial("output control (" + name + ")", null),
                    outputTrial("output " + name, kind)));
        }
        results.add(new FaultResult("input binding", bindingTrial("binding control", false, false),
                bindingTrial("input binding", true, false)));
        results.add(new FaultResult("output binding", bindingTrial("binding control", false, false),
                bindingTrial("output binding", false, true)));
        TransportFixtures.evidence("n2-2-fault-controls.tsv", results.stream().map(FaultResult::line).toList());
        for (FaultResult r : results) {
            assertThat(r.control().equal()).as("control for " + r.fault() + ": " + r.control().line()).isTrue();
            assertThat(r.planted().equal()).as("planted " + r.fault() + " must be detected").isFalse();
            assertThat(r.planted().expectedSha256()).isNotEqualTo(r.planted().actualSha256());
            assertThat(r.planted().firstMismatch()).isGreaterThanOrEqualTo(0);
        }
        assertThat(results.stream().map(FaultResult::fault).collect(Collectors.toSet())).hasSize(12);
    }
}
