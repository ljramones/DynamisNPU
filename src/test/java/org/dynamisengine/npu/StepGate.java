package org.dynamisengine.npu;

import java.lang.reflect.Field;
import java.time.Duration;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.locks.ReentrantLock;

/**
 * Test-only seam (N1 session corrections, finding A). Parks a thread as it enters one public
 * step of an {@link NpuSession} ({@code setInput}, {@code submit}, {@code await} or
 * {@code output}): it replaces the session's private owner lock, by reflection, with this
 * instrumented subclass, whose {@link #tryLock()} parks the n-th entry into the named step after
 * the lock is taken and before the step touches the handle. Production code has no hook for it.
 *
 * <p>Each public step takes the owner lock first, before the session handle, so the park point is
 * the same on the reviewed and the corrected code: after the previous native call has returned
 * and before the step's own native call. Before the correction no handle protection is held
 * there; after it, the compound run's protection is. A test should confirm the point with native
 * counters, because a gate that never fires fails {@link #awaitParked} instead of passing.
 */
final class StepGate extends ReentrantLock {

    private static final Set<String> PLUMBING = Set.of("owned", "ownedRun");
    private static final StackWalker WALKER = StackWalker.getInstance();

    private final String step;
    private final int occurrence;
    private final Duration hold;
    private final AtomicInteger entries = new AtomicInteger();
    private final CountDownLatch parked = new CountDownLatch(1);
    private final CountDownLatch resumed = new CountDownLatch(1);
    private volatile boolean released;
    private volatile boolean holdExpired;

    private StepGate(String step, int occurrence, Duration hold) {
        this.step = step;
        this.occurrence = occurrence;
        this.hold = hold;
    }

    /** Installs a gate on an idle session: the {@code occurrence}-th entry into {@code step} parks. */
    static StepGate install(NpuSession session, String step, int occurrence) {
        StepGate gate = new StepGate(step, occurrence, Duration.ofSeconds(30));
        try {
            Field owner = NpuSession.class.getDeclaredField("owner");
            owner.setAccessible(true);
            ReentrantLock previous = (ReentrantLock) owner.get(session);
            if (previous.isLocked()) {
                throw new IllegalStateException("install the gate on an idle session");
            }
            owner.set(session, gate);
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException("cannot install the step gate", e);
        }
        return gate;
    }

    @Override
    public boolean tryLock() {
        boolean acquired = super.tryLock();
        if (acquired && callingStep().filter(step::equals).isPresent() && entries.incrementAndGet() == occurrence) {
            parked.countDown();
            try {
                if (!resumed.await(hold.toMillis(), TimeUnit.MILLISECONDS)) {
                    holdExpired = true;   // never released: let the step go on rather than hang the suite
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }
        return acquired;
    }

    /** True once a thread is parked at the step; false if none arrives within {@code timeout}. */
    boolean awaitParked(Duration timeout) throws InterruptedException {
        return parked.await(timeout.toMillis(), TimeUnit.MILLISECONDS);
    }

    /** True while the parked thread has not been let go. */
    boolean holding() {
        return parked.getCount() == 0 && !released && !holdExpired;
    }

    /** Lets the parked thread continue (idempotent). */
    void resume() {
        released = true;
        resumed.countDown();
    }

    /** True if the parked thread gave up waiting for {@link #resume()}. */
    boolean holdExpired() {
        return holdExpired;
    }

    /** The public NpuSession method on whose behalf the owner lock is being taken. */
    private static Optional<String> callingStep() {
        return WALKER.walk(frames -> frames
                .filter(f -> f.getClassName().equals(NpuSession.class.getName()))
                .map(StackWalker.StackFrame::getMethodName)
                .filter(m -> !PLUMBING.contains(m) && !m.startsWith("lambda$"))
                .findFirst());
    }
}
