package org.dynamisengine.npu;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;

/**
 * A confined arena that counts the bytes requested from it (N2.4 copy accounting). Every allocation
 * method of {@link Arena}, including the string and layout conveniences, ends in
 * {@link #allocate(long, long)}. Alignment padding inside the delegate is not observable and is not
 * counted. Not thread-safe; used only by the thread that created it.
 */
final class CountingArena implements Arena {

    private final Arena delegate = Arena.ofConfined();
    private long requested;
    static int opened, closed;
    CountingArena() { opened++; }


    @Override
    public MemorySegment allocate(long byteSize, long byteAlignment) {
        MemorySegment segment = delegate.allocate(byteSize, byteAlignment);
        requested += byteSize;
        return segment;
    }

    /** Bytes requested so far. */
    long requested() {
        return requested;
    }

    @Override
    public MemorySegment.Scope scope() {
        return delegate.scope();
    }

    @Override
    public void close() {
        delegate.close();
        if (delegate.scope().isAlive()) throw new AssertionError("arena still live");
        closed++;
    }
}
