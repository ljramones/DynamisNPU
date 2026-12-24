package org.dynamisengine.npu;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.dynamisengine.npu.internal.Json;

/**
 * Placement evidence, kept in separate fields so a request is never mistaken for an
 * observation.
 *
 * @param availableComputeUnits units Core AI reports on this device ({@code ComputeUnitKind.availableKinds})
 * @param requestedPolicy       the policy passed at load
 * @param requestedAllowedUnits units the specialization options allow
 * @param requestedPreferredUnit the preferred unit, or "none"
 * @param specializationSource  "cache" if Core AI returned a cached specialization, else "specialized"
 * @param plannedPlacement      Core AI's planned placement, or "unknown"
 * @param observedExecution     where work was observed to run, or "not observed"
 * @param unknowns              what this record cannot establish
 */
public record PlacementRecord(List<String> availableComputeUnits, String requestedPolicy,
                              List<String> requestedAllowedUnits, String requestedPreferredUnit,
                              String specializationSource, String plannedPlacement, String observedExecution,
                              List<String> unknowns) {

    public PlacementRecord {
        availableComputeUnits = List.copyOf(availableComputeUnits);
        requestedAllowedUnits = List.copyOf(requestedAllowedUnits);
        unknowns = List.copyOf(unknowns);
    }

    @SuppressWarnings("unchecked")
    static PlacementRecord fromModelReport(String reportJson) {
        Map<String, Object> report = Json.parseObject(reportJson);
        Map<String, Object> runtime = (Map<String, Object>) report.get("runtime");
        List<String> available = strings(runtime.get("available_compute_unit_kinds"));
        List<String> allowed = strings(report.get("requested_allowed_kinds"));
        Object preferred = report.get("requested_preferred_kind");
        List<String> unknowns = new ArrayList<>();
        unknowns.add("planned placement: " + report.get("planned_placement_note"));
        unknowns.add("observed execution: the public Core AI API reports no per-run placement; "
                + "attribution needs external evidence such as ANE power-rail activity sampled outside the "
                + "application privilege boundary");
        if (allowed.size() > 1) {
            unknowns.add("fallback: with several units allowed, Core AI may place any operation on any of them");
        }
        return new PlacementRecord(available, (String) report.get("requested_policy"), allowed,
                preferred == null ? "none" : (String) preferred, (String) report.get("specialization_source"),
                "unknown", "not observed", unknowns);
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
                + ",\"requested_allowed_units\":" + array(requestedAllowedUnits)
                + ",\"requested_preferred_unit\":" + Json.quote(requestedPreferredUnit)
                + ",\"specialization_source\":" + Json.quote(specializationSource)
                + ",\"planned_placement\":" + Json.quote(plannedPlacement)
                + ",\"observed_execution\":" + Json.quote(observedExecution)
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
