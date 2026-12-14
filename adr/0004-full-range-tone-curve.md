# ADR-0004: Tone curve uses the full 16-bit range (25/50/25 zones)

- **Status:** Accepted
- **Date:** 2026-12-15
- **Keywords:** soft-clip, tone-curve, shoulders, 16-bit, output-range
- **Touches:** `depth_stage.py` (`_soft_clip`, shoulder warning in `post_one`), `README.md`

## Context

`_soft_clip` reserved the outer 12.5 % of the 16-bit range on each side as unused
and kept the linear zone at 37.5-62.5 % (24576-40960, +-8192 levels = +-32
8-bit levels around 128). That wasted a quarter of the code range and made
the identity zone narrow, so more pixels fell into the compressed shoulders.

## Decision

- 0-25 %: exponential lower shoulder (0-16384)
- 25-75 %: linear identity (16384-49152, +-64 8-bit levels around 128)
- 75-100 %: exponential upper shoulder (49152-65535)

Shoulder shapes are unchanged (C1 at the joins, zero slope at the ends 0 and
65535). Exact `0` stays the background sentinel; real depth is floored at 1 so it
cannot collide with it. The "tone shoulders" warning threshold moved to 16384 /
49152 accordingly.

## Evidence

Unit check of `_soft_clip`: 16384 -> 16384, 30000 -> 30000, 49152 -> 49152,
65535 -> 65535, 0 -> 0 (sentinel), 0.3 and -50 -> 1, 70000 -> 65535.

## Consequences

- Linear zone is 2x wider, and the usable range is fully used.
- Consumers that assumed outputs stay within 12.5-87.5 % (editor, extension,
  poi plugin) will now see values near 0 and 65535 (R byte 0 and 255); check
  them if they clamp or treat 0 specially. Only previously-rendered files need
  re-rendering to match.
- Supersedes only the zone numbers of the earlier tone curve (no prior ADR).
