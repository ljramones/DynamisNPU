import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.stream.Stream;
import org.dynamisengine.npu.ComputePolicy;
import org.dynamisengine.npu.FunctionSignature;
import org.dynamisengine.npu.ModelArtifact;
import org.dynamisengine.npu.NpuModel;
import org.dynamisengine.npu.PlacementRecord;
import org.dynamisengine.npu.TensorSpec;

/**
 * Lesson 02: open a model package and print what it declares, without running a prediction.
 *
 * <p>Usage: {@code InspectModel [fixture-dir]} (default {@code fixture}).
 */
public final class InspectModel {
    public static void main(String[] args) throws IOException {
        Path fixture = Path.of(args.length > 0 ? args[0] : "fixture");
        Path asset = fixture.resolve("tiny-mlp.aimodel");
        if (!Files.isDirectory(asset)) {
            System.err.println("Model package not found: " + asset + " (see \"Get the test model\" in docs/Getting-Started.md)");
            System.exit(2);
        }

        // An .aimodel package is a directory, not a single file.
        try (Stream<Path> files = Files.list(asset)) {
            System.out.println("Package tiny-mlp.aimodel contains: "
                    + String.join(", ", files.map(p -> p.getFileName().toString()).sorted().toList()));
        }

        // inspect() fixes the package's content identity before anything is loaded.
        ModelArtifact artifact = ModelArtifact.inspect(asset);
        System.out.println("Content SHA-256: " + artifact.sha256());

        // prepare() loads and specializes the model for one policy. CPU-only is the enforceable one.
        try (NpuModel model = artifact.prepare(ComputePolicy.CPU_ONLY)) {
            for (String function : model.functionNames()) {
                FunctionSignature sig = model.signature(function);
                System.out.println("Function " + sig.name() + ":");
                for (TensorSpec in : sig.inputs()) System.out.println("  input  " + describe(in));
                for (TensorSpec out : sig.outputs()) System.out.println("  output " + describe(out));
                System.out.println("  state  " + (sig.states().isEmpty() ? "none (stateless)" : sig.states()));
            }
            PlacementRecord placement = model.placement();
            System.out.println("Requested policy: " + placement.requestedPolicy()
                    + ", enforced restriction: " + placement.enforcedRestriction()
                    + ", fallback permitted: " + placement.fallbackPermitted());
            System.out.println("Specialization source: " + placement.specializationSource());
            System.out.println("Planned placement: " + placement.plannedPlacement()
                    + ", observed placement: " + placement.observedPlacement());
        }
        System.out.println("Model closed. No prediction was submitted.");
    }

    private static String describe(TensorSpec spec) {
        long bytes = spec.isStatic() ? spec.elementCount() * spec.type().byteSize() : -1;
        return spec.name() + "  " + spec.type() + " " + spec.shape()
                + (spec.isStatic() ? "  (" + spec.elementCount() + " elements, " + bytes + " bytes)" : "  (dynamic)");
    }
}
