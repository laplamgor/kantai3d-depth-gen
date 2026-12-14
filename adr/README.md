# Decision records

Each record is a decision *and* the measurements behind it, plus what was
already rejected. Negative results are kept deliberately: they are what stops
the next session repeating a dead end.

| ADR | decision | status |
|---|---|---|
| [ADR-0001](0001-silhouette-edge-extrapolation.md) | Eroded Voronoi extrapolation + harmonic smoothing for silhouette edges | Accepted |
| [ADR-0002](0002-input-supersampling.md) | Capped 1.5x input supersampling for Depth Pro 2 inference | Accepted |
| [ADR-0003](0003-fov-reference-height.md) | Canonical focal length referenced to image height (fov_k 1.15), removing aspect-ratio depth compression | Accepted |
| [ADR-0004](0004-full-range-tone-curve.md) | Tone curve uses full 16-bit range: 25 % shoulders, 50 % linear | Accepted |
