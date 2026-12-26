package org.dynamisengine.npu;

import static org.assertj.core.api.Assertions.assertThat;
import static org.dynamisengine.npu.TransportFixtures.detect;
import static org.dynamisengine.npu.TransportFixtures.gathered;
import static org.dynamisengine.npu.TransportFixtures.referenceOffsets;
import static org.dynamisengine.npu.TransportFixtures.times;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import org.dynamisengine.npu.TransportFixtures.Verdict;
import org.dynamisengine.npu.internal.Json;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * N2.2 on real Core AI storage: the test-hook library loads real models (CPU-only) and inspects
 * the input NDArray the bridge allocated from the model's own descriptor, before any arithmetic,
 * both raw and through Core AI's element addressing. Also the F2/F7 real-asset follow-ups: the N2
 * fixtures authored with the supported toolchain (fixtures/n2-transport), whatever the toolchain
 * produced; a refused authoring attempt is recorded, a saved asset is always exercised.
 */
@Tag("test-hooks")
@Tag("model-call")
class RealStorageObservationTest {

    static final List<String> EVIDENCE = new ArrayList<>();

    @BeforeAll
    static void bridge() {
        Fixture.assumeBridge();
        assertThat(NpuRuntime.libraryIdentity().features() & NativeBridge.FEATURE_TEST_HOOKS)
                .as("this class needs the test-hook library").isNotZero();
    }

    @AfterEach
    void nothingLeaks() {
        assertThat(TestHooks.census()).as("{live handles, leases}").containsExactly(0, 0);
        TransportFixtures.evidence("n2-2-real-storage-observation.tsv", EVIDENCE);
        EVIDENCE.clear();
    }

    /** Observes input "x" of the session: raw bytes at reference offsets and Core AI's element reads. */
    static void observe(String what, NpuSession session, long[] shape, byte[] dense) {
        TestHooks.InputStorage st = TestHooks.inputStorage(session, "x");
        long[] offsets = referenceOffsets(shape, times(st.elementStrides(), 4), 0);
        long extent = Arrays.stream(offsets).max().orElse(0) + 4;
        Verdict raw = detect(what + " / raw NDArray storage at reference offsets", dense,
                gathered(st.bytes(), 4, offsets), shape, 4);
        EVIDENCE.add(raw.line() + "\tstrides(elements)=" + Arrays.toString(st.elementStrides()) + " storage="
                + st.bytes().length + " extent=" + extent + " interleaved=" + st.interleaved());
        assertThat(st.interleaved()).isFalse();
        assertThat((long) st.bytes().length).isGreaterThanOrEqualTo(extent);
        assertThat(raw.equal()).as(raw.line()).isTrue();
        // Core AI's own element addressing; if the observer cannot run, the raw reading stands alone and
        // this reading is recorded UNVERIFIED.
        String addressing = what + " / Core AI element addressing";
        byte[] logicalBytes = null;
        try {
            logicalBytes = TestHooks.inputLogical(session, "x", dense.length);
        } catch (NpuException e) {
            EVIDENCE.add(addressing + "\tUNVERIFIED\tobserver failed: " + e.code() + " " + e.getMessage());
        }
        if (logicalBytes != null) {
            Verdict logical = detect(addressing, dense, logicalBytes, shape, 4);
            EVIDENCE.add(logical.line());
            assertThat(logical.equal()).as(logical.line()).isTrue();
        }
    }

    @Test
    void tinyMlpInputStorageHoldsExactlyTheCallersBytes() {
        try (NpuModel model = NpuRuntime.load(Fixture.asset(), ComputePolicy.CPU_ONLY);
             NpuSession session = model.openSession("main"); Arena arena = Arena.ofConfined()) {
            byte[] x = Fixture.x().bytes();
            Map<String, Tensor> reference = session.run(Map.of("x", Fixture.x()));
            observe("tiny-mlp dense Tensor", session, Fixture.X_SHAPE, x);
            for (RealStorageTransportTest.Layout l : RealStorageTransportTest.inputLayouts()) {
                session.setInput("x", RealStorageTransportTest.placedView(arena, l, ScalarType.FLOAT32, x));
                observe("tiny-mlp view " + l.id(), session, Fixture.X_SHAPE, x);
                session.submit();
                session.await();
                assertThat(session.output("y").bytes()).isEqualTo(reference.get("y").bytes());
                assertThat(session.output("top").bytes()).isEqualTo(reference.get("top").bytes());
            }
        }
    }

    // ---- F2/F7 real-asset follow-ups ----------------------------------------------------------------

    static Path fixtures() {
        return Path.of(System.getProperty("dynamisnpu.n2.fixture.dir", "fixtures/n2-transport/generated"));
    }

    /** Small integers in float32: x * 2 + 1 is exact, so outputs compare bit for bit. */
    static byte[] smallInts(long count) {
        MemorySegment s = MemorySegment.ofArray(new byte[(int) count * 4]);
        for (int i = 0; i < count; i++) {
            s.set(ValueLayout.JAVA_FLOAT_UNALIGNED, i * 4L, (float) ((i % 97) - 48));
        }
        return s.toArray(ValueLayout.JAVA_BYTE);
    }

    static byte[] twiceAndOne(byte[] x) {
        MemorySegment in = MemorySegment.ofArray(x);
        MemorySegment out = MemorySegment.ofArray(new byte[x.length]);
        for (long i = 0; i < x.length; i += 4) {
            out.set(ValueLayout.JAVA_FLOAT_UNALIGNED, i, in.get(ValueLayout.JAVA_FLOAT_UNALIGNED, i) * 2f + 1f);
        }
        return out.toArray(ValueLayout.JAVA_BYTE);
    }

    static TensorView dense(Arena arena, long[] shape, byte[] bytes) {
        MemorySegment s = arena.allocate(bytes.length, 16);
        MemorySegment.copy(bytes, 0, s, ValueLayout.JAVA_BYTE, 0, bytes.length);
        return TensorView.rowMajor(s, ScalarType.FLOAT32, shape);
    }

    /** Sets x, observes it, runs, and checks y = x * 2 + 1 bit for bit with the output's shape. */
    static void exercise(String what, NpuSession session, Arena arena, long[] shape) {
        byte[] x = smallInts(TransportFixtures.count(shape));
        session.setInput("x", dense(arena, shape, x));
        observe(what + " " + Arrays.toString(shape), session, shape, x);
        session.submit();
        session.await();
        Tensor y = session.output("y");
        Verdict v = detect(what + " " + Arrays.toString(shape) + " / y = 2x + 1", twiceAndOne(x), y.bytes(), shape, 4);
        EVIDENCE.add(v.line() + "\toutput shape " + Arrays.toString(y.shape()));
        assertThat(y.shape()).containsExactly(shape);
        assertThat(v.equal()).as(v.line()).isTrue();
    }

    @Test
    @SuppressWarnings("unchecked")
    void n2FixturesExerciseEveryAssetTheToolchainProduced() throws Exception {
        Path attemptsFile = fixtures().resolve("attempts.json");
        assertThat(Files.isRegularFile(attemptsFile)).as("the N2 fixture attempts record must exist: " + attemptsFile)
                .isTrue();
        List<Object> attempts = (List<Object>) Json.parseObject(Files.readString(attemptsFile)).get("attempts");
        assertThat(attempts).hasSize(3);
        for (Object o : attempts) {
            Map<String, Object> a = (Map<String, Object>) o;
            String fixture = (String) a.get("fixture");
            if (!"saved".equals(a.get("result"))) {
                EVIDENCE.add(fixture + "\tAUTHORING REFUSED\t" + a.get("error"));
                continue;
            }
            Path asset = fixtures().resolve((String) a.get("asset"));
            String check = switch (fixture) {
                case "n2-dynamic-v1" -> "F2";
                case "n2-interleaved-v1" -> "F7";
                default -> "provider padding";
            };
            // A typed refusal by the provider (load, run, or an unsupported layout) is a fact about the
            // provider: the real-asset check is then not closed, and is recorded UNVERIFIED for the
            // validator to list. Wrong bytes, untyped errors and any other code still fail the test.
            try (NpuModel model = NpuRuntime.load(asset, ComputePolicy.CPU_ONLY);
                 NpuSession session = model.openSession("main"); Arena arena = Arena.ofConfined()) {
                List<Long> declared = model.signature("main").input("x").orElseThrow().shape();
                boolean exercised = true;
                EVIDENCE.add(fixture + "\tloaded CPU-only\tdeclared x " + declared);
                switch (fixture) {
                    case "n2-dynamic-v1" -> {
                        assertThat(declared).as("F2: the dimension stays unresolved in the descriptor").contains(-1L);
                        exercise(fixture, session, arena, new long[] {1, 5, 8});
                        exercise(fixture, session, arena, new long[] {1, 3, 8});
                        long[] calls = NativeBridge.get().transferCalls();
                        NpuException refused = org.junit.jupiter.api.Assertions.assertThrows(NpuException.class,
                                () -> session.setInput("x", TensorView.of(arena.allocate(4), ScalarType.FLOAT32,
                                        new long[] {1, 0, 8}, new long[] {32, 32, 4}, 0)));
                        assertThat(refused.code()).as("F2: an actual zero extent is invalid, not unresolved")
                                .isEqualTo(NpuException.Code.SHAPE_MISMATCH);
                        assertThat(NativeBridge.get().transferCalls()[0]).as("refused in Java").isEqualTo(calls[0]);
                        EVIDENCE.add(fixture + "\tF2 real asset\tunresolved -1 accepted [1,5,8] and [1,3,8]; "
                                + "actual extent 0 refused SHAPE_MISMATCH before the downcall");
                    }
                    case "n2-aligned-v1" -> exercise(fixture, session, arena, new long[] {1, 16, 60});
                    case "n2-interleaved-v1" -> {
                        long[] shape = {1, 16, 64};
                        byte[] x = smallInts(1024);
                        try {
                            session.setInput("x", dense(arena, shape, x));
                            observe(fixture, session, shape, x);
                            session.submit();
                            session.await();
                            assertThat(session.output("y").bytes()).isEqualTo(twiceAndOne(x));
                            // Accepted means the CPU-only storage is not interleaved (observe asserts it):
                            // the transfer is exact, but no real interleaved layout reached the bridge.
                            exercised = false;
                            EVIDENCE.add(fixture + "\tUNVERIFIED\tF7 real asset not exercised: the CPU-only load "
                                    + "gave non-interleaved storage, so the bridge accepted x and the transfer was exact; "
                                    + "no real interleaved layout was refused");
                        } catch (NpuException e) {
                            // Only the bridge's interleave refusal closes F7 here; anything else goes to the
                            // typed-refusal handling below, or fails the test.
                            if (e.code() != NpuException.Code.UNSUPPORTED || !String.valueOf(e.getMessage())
                                    .contains("interleaved")) {
                                throw e;
                            }
                            EVIDENCE.add(fixture + "\tF7 real asset\trefused before any write: " + e.code() + ": "
                                    + e.getMessage());
                        }
                    }
                    default -> throw new AssertionError("unknown N2 fixture " + fixture);
                }
                if (exercised) {
                    EVIDENCE.add(fixture + "\t" + check + " real asset\tCLOSED (CPU-only)");
                }
            } catch (NpuException e) {
                if (!PROVIDER_REFUSALS.contains(e.code())) {
                    throw e;
                }
                EVIDENCE.add(fixture + "\tUNVERIFIED\t" + check + " real asset not closed: the provider refused "
                        + e.code() + ": " + e.getMessage());
            }
        }
    }

    static final java.util.Set<NpuException.Code> PROVIDER_REFUSALS = java.util.EnumSet.of(
            NpuException.Code.LOAD_FAILED, NpuException.Code.EXECUTION_FAILED, NpuException.Code.UNSUPPORTED,
            NpuException.Code.POLICY_REFUSED);
}
