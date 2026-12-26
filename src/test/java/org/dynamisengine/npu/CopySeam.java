package org.dynamisengine.npu;

import java.util.concurrent.atomic.AtomicLong;

/**
 * Test version of the library's {@code CopySeam}, whose {@code afterElement} is empty. The test
 * classes come first on Surefire's class path, so in tests this class replaces the library's; the
 * library's JAR is built from src/main only and never contains it. Unarmed, it does nothing. Armed,
 * it acts once, on one thread, after a chosen element of a chosen copy direction, before the copy's
 * next access: a test can then close the caller's arena from another thread, or fail the copy on
 * still-live storage, at an exact point.
 */
final class CopySeam {

    /** What to do at the chosen point. It may block, close an arena, or throw. */
    interface Action {
        void at(long elementsDone);
    }

    private record Plan(Thread thread, boolean scatter, long element, Action action) {
    }

    private static volatile Plan plan;
    private static final AtomicLong FIRED = new AtomicLong();

    private CopySeam() {
    }

    /** Arms one stop for {@code thread}'s next copy in this direction, after {@code element} elements. */
    static void arm(Thread thread, boolean scatter, long element, Action action) {
        if (plan != null) {
            throw new IllegalStateException("a copy stop is already armed");
        }
        plan = new Plan(thread, scatter, element, action);
    }

    /** Disarms; true when an armed stop had not fired. */
    static boolean disarm() {
        boolean left = plan != null;
        plan = null;
        return left;
    }

    /** Stops that fired since the JVM started. */
    static long fired() {
        return FIRED.get();
    }

    static void afterElement(boolean scatter, long elementsDone) {
        Plan p = plan;
        if (p == null || p.scatter() != scatter || p.element() != elementsDone || p.thread() != Thread.currentThread()) {
            return;
        }
        plan = null;
        FIRED.incrementAndGet();
        p.action().at(elementsDone);
    }
}
