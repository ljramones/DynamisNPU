package org.dynamisengine.npu;

import java.util.Map;
import org.dynamisengine.npu.internal.Json;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

@Tag("test-hooks")
class StatelessPredictionTest {
    static Tensor input(float v) { return Tensor.ofFloat32(new long[]{1}, new float[]{v}); }

    @Test void preservesOwnedOutputsAcrossFailuresRecoveryAndClose() {
        Tensor first;
        long[] start = TestHooks.census();
        try (var model = TestHooks.model(16, 1); var session = model.openSession("main")) {
            var good = session.predict(Map.of("x", input(1)));
            assertEquals(NpuException.Code.OK, good.status());
            first = good.outputs().get("y");
            var refused = session.predict(Map.of());
            assertEquals(NpuException.Code.INVALID_ARGUMENT, refused.status());
            assertEquals("validation", Json.parseObject(refused.receiptJson()).get("stage"));
            var failure = session.predict(Map.of("x", input(2)));
            assertEquals(NpuException.Code.EXECUTION_FAILED, failure.status());
            assertTrue(failure.outputs().isEmpty());
            assertEquals("await", Json.parseObject(failure.receiptJson()).get("stage"));
            var recovered = session.predict(Map.of("x", input(3)));
            assertEquals(input(3), recovered.outputs().get("y"));
            assertNotEquals(Json.parseObject(good.receiptJson()).get("invocation_id"),
                    Json.parseObject(recovered.receiptJson()).get("invocation_id"));
        }
        assertEquals(input(1), first);
        assertArrayEquals(start, TestHooks.census());
    }

    @Test void allocationRefusalReleasesStagingAndAllowsFreshStorage() {
        long[] start = TestHooks.census();
        try (var model = TestHooks.model(32, -1); var session = model.openSession("main")) {
            var failed = session.predict(Map.of("x", Tensor.ofFloat32(new long[]{2},new float[]{1,2})));
            assertEquals(NpuException.Code.UNAVAILABLE, failed.status());
            assertEquals("binding", Json.parseObject(failed.receiptJson()).get("stage"));
            assertEquals(0L, session.transferLedger().totals().get("bridgeBytesCopied"));
            assertEquals(input(3),session.predict(Map.of("x",input(3))).outputs().get("y"));
        }
        assertArrayEquals(start,TestHooks.census());
    }

    @Test void boundsRefusalsPreservingEveryDeclaredBindingAndTransferCount() {
        try (var model = TestHooks.model(0,1); var session = model.openSession("main")) {
            Tensor value = input(1);
            for (int i = 0; i < 400; i++) {
                String key = i % 2 == 0 ? "bad" + i : "\ud800" + i;
                assertThrows(NpuException.class, () -> session.setInput(key, value));
                assertThrows(NpuException.class, () -> session.output(key));
            }
            String huge = "z".repeat(65536);
            for (int i = 0; i < 3; i++) assertThrows(NpuException.class, () -> session.output(huge));
            assertThrows(NpuException.class, () -> session.output(TransferLedger.REFUSAL_OVERFLOW));
            var ledger = session.transferLedger();
            assertEquals(66, ledger.entries().size());
            assertTrue(ledger.entries().stream().allMatch(e -> e.binding().length() <= 128));
            assertEquals(804L, ledger.totals().get("refused"));
            assertEquals(372, ledger.entry(TransferLedger.REFUSAL_OVERFLOW, TransferLedger.Direction.OUTPUT,
                    TransferLedger.Route.TENSOR).refused());
            assertEquals(input(2), session.run(Map.of("x",input(2))).get("y"));
            assertEquals(804L, session.transferLedger().totals().get("refused"));
        }
    }
}
