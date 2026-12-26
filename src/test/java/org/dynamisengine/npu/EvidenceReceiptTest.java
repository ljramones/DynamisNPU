package org.dynamisengine.npu;

import java.nio.charset.StandardCharsets;
import java.util.HexFormat;
import java.util.Map;
import org.dynamisengine.npu.internal.Json;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

@org.junit.jupiter.api.Tag("test-hooks")
class EvidenceReceiptTest {
    @Test void defaultOmitsFingerprintsAndSeparatesProofFromPrediction() {
        try (var model = TestHooks.model(0, 2); var session = model.openSession("main")) {
            var inputs = Map.of("x", Tensor.ofFloat32(new long[]{2}, new float[]{2,3}));
            var first = session.predict(inputs);
            var diagnostic = session.predict(inputs, Prediction.Profile.DIAGNOSTIC);
            var r = Json.parseObject(first.receiptJson());
            var d = Json.parseObject(diagnostic.receiptJson());
            assertEquals(NpuException.Code.OK, first.status());
            assertEquals("unmet", first.evidenceOutcome(Prediction.EvidenceRequirement.ATTRIBUTABLE_NEURAL_ENGINE));
            assertFalse(Json.write(r.get("inputs")).contains("sha256"));
            assertFalse(Json.write(r.get("outputs")).contains("sha256"));
            assertTrue(Json.write(d.get("inputs")).contains("sha256"));
            assertEquals(r.get("session_id"), d.get("session_id"));
            assertNotEquals(r.get("invocation_id"), d.get("invocation_id"));
            assertEquals(HexFormat.of().formatHex(ModelArtifact.digest().digest(
                first.receiptJson().getBytes(StandardCharsets.UTF_8))),first.receiptSha256());
            assertEquals("dynamisnpu.prediction/2",r.get("schema"));
            assertFalse(first.receiptJson().contains(System.getProperty("user.home")));
        }
    }
}
