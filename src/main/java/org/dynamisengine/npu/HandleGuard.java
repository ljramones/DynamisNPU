package org.dynamisengine.npu;

import java.lang.foreign.MemorySegment;
import java.util.concurrent.locks.Lock;
import java.util.concurrent.locks.ReentrantReadWriteLock;
import java.util.function.Function;
import java.util.function.ToIntFunction;

/**
 * The Java side of a native handle's lifetime (finding F4).
 *
 * <p>Every operation runs under the read lock and sees either the live handle or
 * {@link NpuException.Code#CLOSED}; it can never reach a released handle. {@link #close} takes
 * the write lock without waiting: while any operation is in flight it throws
 * {@link NpuException.Code#BUSY} and the handle stays open, matching the native rule that a
 * handle with a call in flight cannot be released. The handle is cleared only when the native
 * release succeeds, so a failed release leaves it usable and closable again.
 *
 * <p>Close is idempotent, including under concurrency: closers queue on this object's monitor
 * (operations never take it), so of several concurrent closes one releases and the others
 * return normally once it has. Only one native release is ever attempted at a time.
 *
 * <p>The native side enforces the same rules independently with leases and generation-tagged
 * handles, so a C caller, or a Java caller that bypasses this class, gets typed errors too.
 */
final class HandleGuard {

    private final ReentrantReadWriteLock lock = new ReentrantReadWriteLock();
    private final String what;
    private MemorySegment handle;

    HandleGuard(MemorySegment handle, String what) {
        this.handle = handle;
        this.what = what;
    }

    /** Runs {@code operation} with the live handle held open for its duration. */
    <T> T call(Function<MemorySegment, T> operation) {
        Lock read = lock.readLock();
        read.lock();
        try {
            if (handle == null) {
                throw new NpuException(NpuException.Code.CLOSED, what + " is closed");
            }
            return operation.apply(handle);
        } finally {
            read.unlock();
        }
    }

    void run(java.util.function.Consumer<MemorySegment> operation) {
        call(h -> {
            operation.accept(h);
            return null;
        });
    }

    boolean isClosed() {
        Lock read = lock.readLock();
        read.lock();
        try {
            return handle == null;
        } finally {
            read.unlock();
        }
    }

    /**
     * Releases the handle once. BUSY, without waiting or releasing, while an operation is in
     * flight on any thread; the native status otherwise (and the handle stays open on failure).
     */
    synchronized void close(ToIntFunction<MemorySegment> release, NativeBridge bridge, String operation) {
        Lock write = lock.writeLock();
        if (!write.tryLock()) {
            throw new NpuException(NpuException.Code.BUSY, operation + ": a call on this " + what + " is in progress");
        }
        try {
            if (handle == null) {
                return;
            }
            bridge.check(release.applyAsInt(handle), operation);
            handle = null;
        } finally {
            write.unlock();
        }
    }
}
