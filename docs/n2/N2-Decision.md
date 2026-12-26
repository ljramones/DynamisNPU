# N2 PASS, B-1 Option A accepted

Larry Mitchell accepted Astra’s independent review on 25 December 2026. The accepted commit is
`f7b210e111743575b302cd2168ddce0aac0e7219`, tree `3572eccce03e6d92beadd2238b381eb27853ac8c`.
L1, L2 and L3 qualified JAR `c42c78e7b37f2fc1e1dfe149ebca636be1ff7e3ed46c3ef396b7a2cc7462f290`.
The inventory records 251 executed tests and the sole intended NeuralEngineTest skip.
The corrections ZIP digest is `b7bc2ac3457df5a0b88677d23d8e2f05d7381e8813d026371d77759eb6929b90`.
Booking `N2-20261225T2034-0500` closed SUCCESS. This decision supersedes earlier pending-package and B-1 notes.

Larry accepted a one-time launch exception. The first supervisor failed at its initial log write before a driver
launched. The operator created the directory and relaunched under the same booking without repeating rehearsal
or rebooking. Both launch records remain in the N2 archive.

Callers must keep memory valid and accessible throughout a transfer. A pre-write failure preserves the
destination. A successful transfer supplies the whole output. Concurrent invalidation during scatter can
leave partial output. Discard the entire destination on that typed failure and retry into fresh valid storage
while the same result remains current. Completed copy steps give a lower bound. An interrupted bulk step
can report zero despite writes, and a strided step can miss the interrupted element. The logical prefix may
span disjoint addresses. Never use the count as a resume offset or write back through invalid memory.
An interrupted gather preserves the previous binding. All 145 observed failures reconciled exactly in N2.
ABI 2 and explicit caller, staging and bridge copy accounting continue into N3.
