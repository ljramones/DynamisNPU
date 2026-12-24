package org.dynamisengine.npu;

import java.util.List;
import java.util.Objects;
import java.util.Optional;

/**
 * The typed inputs, outputs and states of one model function, as Core AI describes them.
 */
public record FunctionSignature(String name, List<TensorSpec> inputs, List<TensorSpec> outputs,
                                List<TensorSpec> states) {

    public FunctionSignature {
        Objects.requireNonNull(name, "name");
        inputs = List.copyOf(inputs);
        outputs = List.copyOf(outputs);
        states = List.copyOf(states);
    }

    public Optional<TensorSpec> input(String inputName) {
        return inputs.stream().filter(s -> s.name().equals(inputName)).findFirst();
    }

    public Optional<TensorSpec> output(String outputName) {
        return outputs.stream().filter(s -> s.name().equals(outputName)).findFirst();
    }
}
