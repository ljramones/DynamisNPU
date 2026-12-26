package org.dynamisengine.npu;

/**
 * The point between two element steps of a strided copy (N2 corrections, finding B). In this library
 * it does nothing: {@link #afterElement} has an empty body and the JIT removes the call. The test
 * sources hold a class of the same name that stops a copy after a chosen element, so a test can
 * close the caller's arena at an exact point; that class is never part of the library's JAR.
 */
final class CopySeam {

    private CopySeam() {
    }

    /**
     * Reached after each element a non-row-major copy completes, before the next element's access.
     *
     * @param scatter true when the copy writes a caller view (an output), false when it reads one
     * @param elementsDone the elements this copy has completed so far
     */
    static void afterElement(boolean scatter, long elementsDone) {
    }
}
