# N3 acceptance and rollback

Larry Mitchell accepted the stateless Java bridge preview for the qualified M4 Max and the tiny-mlp fixture on 26 December 2026 following Astra’s independent PASS. Qualification attempt 2 closed at 00:49:24 Toronto. Physical placement remains unknown.

| Verified artifact | Identity |
|---|---|
| Commit | `f9e423f11aca30efe8aa1a722cc9e2df8a709e36` |
| Tree | `386f178429e8c2534ccc9c0fe4d46a0b04c65e08` |
| Production JAR | `561ead9df1f4a254990f6217cb9d062f0bc434609d4481b16e476ed8651197a4` |
| ABI 2 library | `b14c65033d416bc5746930e707ddc182a40352510dcd5ccbd6eb11b976442b37` |
| Astra review ZIP | `3e267e9cf8e16f63648ef04d002abd5f3c04c04bef7bb9b5b28b3f3fd288e87a` |

To roll back, select the accepted JAR and its matching library together, or create a fresh detached worktree at the exact commit above. Preserve both qualification attempts and the accepted review. The N4a engineering clone records the accepted object at `refs/rollback/accepted-n3`.
