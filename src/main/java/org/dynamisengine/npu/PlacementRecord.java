package org.dynamisengine.npu;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.dynamisengine.npu.internal.Json;

/**
 * Placement facts, kept in separate fields so a request is never mistaken for a permission,
 * and neither for an observation.
 *
 * <p>Without evidence, placement is {@code "unknown"}. Core AI 27.2 reports neither planned nor
 * observed per-operation placement through its public API, and this runtime records no
 * observation, so both placement fields are always {@code "unknown"} and
 * {@link #evidenceSource()} is {@code "none"}. Establishing an observation method is outside N1.
 *
 * @param availableComputeUnits units Core AI reports on this device ({@code ComputeUnitKind.availableKinds})
 * @param requestedPolicy       the policy passed at load
 * @param enforcedRestriction   the restriction Core AI enforces for that policy ({@code "cpu-only"}), or "none"
 * @param fallbackPermitted     whether Core AI may use units other than the requested or preferred one
 * @param permittedUnits        units the specialization options permit Core AI to use
 * @param preferredUnit         the preferred unit, or "none"; a preference is not a restriction
 * @param specializationSource  "cache" if Core AI returned a cached specialization, else "specialized"
 * @param plannedPlacement      Core AI's planned placement: "unknown"
 * @param observedPlacement     where work was observed to run: "unknown"
 * @param evidenceSource        what the placement fields rest on: "none"
 * @param unknowns              what this record cannot establish
 */
public record PlacementRecord(List<String> availableComputeUnits, String requestedPolicy, String enforcedRestriction,
                              boolean fallbackPermitted, List<String> permittedUnits, String preferredUnit,
                              String specializationSource, String plannedPlacement, String observedPlacement,
                              String evidenceSource, List<String> unknowns) {

    public PlacementRecord {
        availableComputeUnits = List.copyOf(availableComputeUnits);
        permittedUnits = List.copyOf(permittedUnits);
        unknowns = List.copyOf(unknowns);
    }

    @SuppressWarnings("unchecked")
    static PlacementRecord fromModelReport(String reportJson) {
        Map<String, Object> report = Json.parseObject(reportJson);
        Map<String, Object> runtime = report.get("runtime") instanceof Map<?, ?> m ? (Map<String, Object>) m : Map.of();
        List<String> available = strings(runtime.get("available_compute_unit_kinds"));
        List<String> permitted = strings(report.get("permitted_kinds"));
        Object preferred = report.get("preferred_kind");
        Object restriction = report.get("enforced_restriction");
        boolean fallback = Boolean.TRUE.equals(report.get("fallback_permitted"));
        List<String> unknowns = new ArrayList<>();
        unknowns.add("planned placement: " + report.get("planned_placement_note"));
        unknowns.add("observed placement: Core AI reports no per-invocation placement through its public API, "
                + "and this runtime records no observation; placement is unknown");
        if (fallback) {
            unknowns.add("fallback: with several units permitted, Core AI may place any operation on any of them; "
                    + "a preference does not restrict placement");
        }
        return new PlacementRecord(available, String.valueOf(report.get("requested_policy")),
                restriction instanceof String r ? r : "none", fallback, permitted,
                preferred instanceof String p ? p : "none", String.valueOf(report.get("specialization_source")),
                "unknown", "unknown", "none", unknowns);
    }

    private static List<String> strings(Object value) {
        List<String> out = new ArrayList<>();
        if (value instanceof List<?> list) {
            for (Object item : list) {
                out.add(String.valueOf(item));
            }
        }
        return out;
    }

    /** This record as a JSON object. */
    public String toJson() {
        return "{\"available_compute_units\":" + array(availableComputeUnits)
                + ",\"requested_policy\":" + Json.quote(requestedPolicy)
                + ",\"enforced_restriction\":" + Json.quote(enforcedRestriction)
                + ",\"fallback_permitted\":" + fallbackPermitted
                + ",\"permitted_units\":" + array(permittedUnits)
                + ",\"preferred_unit\":" + Json.quote(preferredUnit)
                + ",\"specialization_source\":" + Json.quote(specializationSource)
                + ",\"planned_placement\":" + Json.quote(plannedPlacement)
                + ",\"observed_placement\":" + Json.quote(observedPlacement)
                + ",\"evidence_source\":" + Json.quote(evidenceSource)
                + ",\"unknowns\":" + array(unknowns) + "}";
    }

    private static String array(List<String> values) {
        StringBuilder out = new StringBuilder("[");
        for (int i = 0; i < values.size(); i++) {
            out.append(i == 0 ? "" : ",").append(Json.quote(values.get(i)));
        }
        return out.append(']').toString();
    }
}
