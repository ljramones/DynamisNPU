# 05 · Caller-owned memory and tensor views

**Objective.** Pass input from, and receive output into, native memory you own (the Java 25 Foreign Function and Memory API), using strided layouts, and account for every copy.

**Prerequisites.** [Getting Started](../../docs/Getting-Started.md) through “Get the test model”. Familiarity with `Arena` and `MemorySegment` helps.

**Working directory:** `npu-work`.

## Run

```sh
javac --release 25 --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  -d classes/05-tensor-memory examples/05-tensor-memory/TensorMemory.java
```

```sh
java --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  --enable-native-access=org.dynamisengine.npu -cp classes/05-tensor-memory TensorMemory fixture
```

## Expected output

```text
Input view: row-major false, byte strides [5120, 320, 4], dense 4096 bytes inside a 5072-byte extent
A dense layout would use byte strides [4096, 256, 4]
Output view: 512 of 512 values equal the heap copy bit for bit; 0 sentinel bytes disturbed
Ledger x INPUT VIEW: completed 1, logical 4096 B, extent 5072 B, Java copied 4096 B, bridge copied 4096 B, heap allocated 0 B, partial 0 B, interrupted 0
Ledger y OUTPUT VIEW: completed 1, logical 2048 B, extent 2536 B, Java copied 2048 B, bridge copied 2048 B, heap allocated 0 B, partial 0 B, interrupted 0
Ledger y OUTPUT TENSOR: completed 1, logical 2048 B, extent 2048 B, Java copied 2048 B, bridge copied 2048 B, heap allocated 2048 B, partial 0 B, interrupted 0
View over closed memory: refused with INVALID_ARGUMENT
PASS: strided input and output, sentinels intact, every copy accounted for
```

## Explanation

`TensorView.of(segment, type, shape, byteStrides, byteOffset)` describes elements inside your memory. Strides are in **bytes**. Here each 64-value input row is followed by 16 unused floats, so the element strides `{1280, 80, 1}` become byte strides `{5120, 320, 4}`. A dense layout would use `{4096, 256, 4}`.

`setInput(name, view)` gathers the view's elements into a private staging area, and the bridge then copies them into Core AI. After it returns you may change or free your memory. `readOutput(name, view)` scatters a result into your view and never touches bytes outside it: every sentinel byte must survive. An output view must be writable, alive and non-overlapping.

The transfer ledger counts every movement on the Java side by binding, direction and route. `logical` is the tensor's payload; `extent` is the span of memory the view could address. Every transfer is a copy: there is no zero-copy path. Copies made inside Core AI are not visible and are not counted.

The arena owns the memory: once it is closed, a view over it is refused with `INVALID_ARGUMENT` before any native call. If another thread closes the arena *during* an output copy, the call fails, elements already written stay written (a row-major prefix), and the ledger counts them as partial. Recover by reading the output again into valid memory; the result is kept until the next run. This lesson does not provoke that race.

**Common failure.** `INVALID_ARGUMENT` from `TensorView.of`: a stride or offset that is not a multiple of the element size, or a view that does not fit its segment.

**Next:** [06-session-reuse](../06-session-reuse/README.md).
