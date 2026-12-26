// The compute-policy table (requested versus permitted versus observed).
//
// Decided before any Core AI call. Only cpu-only is enforceable on Core AI:
// a preference permits fallback to every other allowed kind, and Core AI
// cannot exclude the GPU while allowing the Neural Engine, or require the
// Neural Engine. Those hard restrictions are refused before submission.
//
// No Core AI dependency: this file is also compiled into the self-test.

enum PreferredKind: Sendable {
    case cpu, gpu, neuralEngine
}

struct PolicyDecision: Sendable, Equatable {
    let code: Int32
    let name: String
    /// "cpu-only" when the provider guarantees the restriction, else "none".
    let enforcedRestriction: String
    let fallbackPermitted: Bool
    let preference: PreferredKind?
    let isCPUOnly: Bool
}

enum PolicyTable {
    static let refused: [(Int32, String, String)] = [
        (5, "exclude-gpu",
         "Core AI cannot exclude the GPU while allowing the Neural Engine; only cpu-only is enforceable"),
        (6, "require-neural-engine",
         "Core AI cannot require Neural Engine execution; a preference permits fallback"),
    ]

    static func decide(_ code: Int32) throws -> PolicyDecision {
        switch code {
        case 0:
            return PolicyDecision(code: 0, name: "default", enforcedRestriction: "none", fallbackPermitted: true,
                                  preference: nil, isCPUOnly: false)
        case 1:
            return PolicyDecision(code: 1, name: "cpu-only", enforcedRestriction: "cpu-only", fallbackPermitted: false,
                                  preference: nil, isCPUOnly: true)
        case 2:
            return PolicyDecision(code: 2, name: "prefer-cpu", enforcedRestriction: "none", fallbackPermitted: true,
                                  preference: .cpu, isCPUOnly: false)
        case 3:
            return PolicyDecision(code: 3, name: "prefer-gpu", enforcedRestriction: "none", fallbackPermitted: true,
                                  preference: .gpu, isCPUOnly: false)
        case 4:
            return PolicyDecision(code: 4, name: "prefer-neural-engine", enforcedRestriction: "none",
                                  fallbackPermitted: true, preference: .neuralEngine, isCPUOnly: false)
        default:
            if let entry = refused.first(where: { $0.0 == code }) {
                throw BridgeError(Status.policyRefused,
                                  "policy \(entry.1) refused before specialization: \(entry.2)")
            }
            throw BridgeError(Status.invalidArgument, "unknown compute policy \(code)")
        }
    }

    /// The table as reported by dnpu_runtime_info.
    static var report: [String: Any] {
        var accepted: [[String: Any]] = []
        for code: Int32 in 0...4 {
            if let decision = try? decide(code) {
                accepted.append([
                    "code": Int(code), "name": decision.name,
                    "enforced_restriction": decision.enforcedRestriction,
                    "fallback_permitted": decision.fallbackPermitted,
                ])
            }
        }
        return [
            "accepted": accepted,
            "refused": refused.map { ["code": Int($0.0), "name": $0.1, "reason": $0.2] as [String: Any] },
            "enforceable_restrictions": ["cpu-only"],
        ]
    }
}
