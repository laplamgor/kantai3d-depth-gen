# Project instructions — kantai3d-depth-gen

## Read before changing anything

1. `README.md` — what every script and flag does.
2. `adr/README.md` — index of decision records. Each one is a decision *and* the
   measurements behind it, plus what was already rejected.

`adr/` is gitignored, so it exists only on this machine. If it is missing, say so
and ask — do not reconstruct its history from memory.

## Hard constraints

- **Fully automated.** No manual masking, no per-image prompt edits, no
  per-character anchoring. All parameters are keyed by *image stem*, never by
  character. The same file must always render the same way.
- **Must fit a 12 GB CUDA GPU** (RTX 4070 Ti). A lever that needs more VRAM is
  not a solution, however good it looks
- **Do not use the `E:` drive** (volume label `H`). It is a faulty, very slow
  local HDD. No scratch, no weights, no caches. `C:` is the only other local
  disk but has ~32 GB free, which does not fit the 30.9 GB Qwen-2.1 checkpoint;
  `Y:`/`Z:` are network drives and equally unsuitable for large model files.
  Check free space before placing anything large, and say so if nothing fits.
- **Keep work on the GPU where it pays.** Prefer a resident model when it fits
  with headroom. On this 12 GB card it does not: resident Turbo8 ran 370 s vs
  41 s with `enable_model_cpu_offload()`, at 12.88/12.88 GB VRAM. If CPU and GPU
  are both at 100%, treat it as a symptom to investigate — read the timings
  before concluding which device should be busy.

## Keeping the records current

- **Adding a decision?** Write `adr/NNNN-short-slug.md` from the template (Status,
  Date, Keywords, Touches, then Context / Decision / Evidence / Consequences) and
  add a row to the index in `adr/README.md`.
- **Changing an earlier decision?** Do not rewrite it silently. Mark the old one
  `Superseded by ADR-NNNN` and add the new record with the new evidence.
- **Rejecting something?** Record it with the numbers. Negative results are the
  most valuable records here — they stop the next session repeating them.
