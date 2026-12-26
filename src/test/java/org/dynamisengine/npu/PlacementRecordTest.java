package org.dynamisengine.npu;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.Locale;
import java.util.Map;
import org.dynamisengine.npu.internal.Json;
import org.junit.jupiter.api.Test;

/**
 * Placement records keep available, requested, enforced, permitted, preferred, planned and
 * observed apart, default placement to unknown, and (finding F8) never propose an
 * attribution method in consumer-visible text.
 */
class PlacementRecordTest {

    private static String report(String policy, String restriction, boolean fallback, String permitted,
                                 String preferred) {
        return "{\"requested_policy\":\"" + policy + "\",\"enforced_restriction\":" + restriction
                + ",\"fallback_permitted\":" + fallback + ",\"permitted_kinds\":" + permitted
                + ",\"preferred_kind\":" + preferred + ",\"specialization_source\":\"specialized\""
                + ",\"planned_placement\":null,\"planned_placement_note\":\"no public API reports planned placement\""
                + ",\"observed_placement\":\"unknown\""
                + ",\"runtime\":{\"available_compute_unit_kinds\":[\"cpu\",\"gpu\",\"neuralEngine\"]}}";
    }

    @Test
    void cpuOnlyIsEnforcedWithoutFallback() {
        PlacementRecord r = PlacementRecord.fromModelReport(report("cpu-only", "\"cpu-only\"", false, "[\"cpu\"]", "null"));
        assertThat(r.requestedPolicy()).isEqualTo("cpu-only");
        assertThat(r.enforcedRestriction()).isEqualTo("cpu-only");
        assertThat(r.fallbackPermitted()).isFalse();
        assertThat(r.permittedUnits()).containsExactly("cpu");
        assertThat(r.preferredUnit()).isEqualTo("none");
        assertThat(r.availableComputeUnits()).containsExactly("cpu", "gpu", "neuralEngine");
    }

    @Test
    void aPreferenceIsNotARestrictionAndPlacementStaysUnknown() {
        PlacementRecord r = PlacementRecord.fromModelReport(report("prefer-neural-engine", "null", true,
                "[\"cpu\",\"gpu\",\"neuralEngine\"]", "\"neuralEngine\""));
        assertThat(r.enforcedRestriction()).isEqualTo("none");
        assertThat(r.fallbackPermitted()).isTrue();
        assertThat(r.preferredUnit()).isEqualTo("neuralEngine");
        assertThat(r.permittedUnits()).containsExactly("cpu", "gpu", "neuralEngine");
        assertThat(r.plannedPlacement()).isEqualTo("unknown");
        assertThat(r.observedPlacement()).isEqualTo("unknown");
        assertThat(r.evidenceSource()).isEqualTo("none");
        assertThat(r.unknowns()).anyMatch(u -> u.startsWith("fallback:"));
        Map<String, Object> json = Json.parseObject(r.toJson());
        assertThat(json).containsEntry("observed_placement", "unknown").containsEntry("planned_placement", "unknown")
                .containsEntry("evidence_source", "none").containsEntry("fallback_permitted", true)
                .containsEntry("preferred_unit", "neuralEngine");
    }

    @Test
    void noAttributionMethodIsProposedF8() {
        for (String policyReport : new String[] {
                report("cpu-only", "\"cpu-only\"", false, "[\"cpu\"]", "null"),
                report("default", "null", true, "[\"cpu\",\"gpu\",\"neuralEngine\"]", "null")}) {
            String text = PlacementRecord.fromModelReport(policyReport).toJson().toLowerCase(Locale.ROOT);
            for (String forbidden : new String[] {"rail", "power", "sampl", "powermetrics", "energy", "watt",
                    "attribution needs", "privilege boundary"}) {
                assertThat(text).as("placement text must not propose '%s'", forbidden).doesNotContain(forbidden);
            }
        }
    }

    @Test
    void missingFieldsDegradeToUnknownNotToClaims() {
        PlacementRecord r = PlacementRecord.fromModelReport("{\"requested_policy\":\"default\"}");
        assertThat(r.enforcedRestriction()).isEqualTo("none");
        assertThat(r.fallbackPermitted()).isFalse();
        assertThat(r.permittedUnits()).isEmpty();
        assertThat(r.availableComputeUnits()).isEmpty();
        assertThat(r.observedPlacement()).isEqualTo("unknown");
    }
}
