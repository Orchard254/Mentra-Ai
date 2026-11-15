# ADR 0010 — Explicit V2 devices and conservative portable recovery

2026-11-15, #166. G01 execution/recovery and G02 independent generation infrastructure;
no G04/G05/G08 learning graduation. Extend existing infrastructure/artifacts domains.
Preserve model shape, tokenizer, accepted digests, native objective and V1 code.

CPU remains the default. `mentra v2 --device cuda ...` fails if CUDA is unavailable;
`auto` records its actual choice. Model, inputs, targets, gradients and AdamW moments
share that device. Unfused/noncapturable AdamW scalar step counters intentionally
remain CPU per PyTorch. The hardware probe does actual forward/backward/update on
the selected device and records placement and synchronization-bounded timing.
CUDA uses FP32, no TF32, deterministic algorithms and math SDPA for conservative
recovery; no AMP/kernel speedup claim. CPU numerical defaults remain unchanged.

New-lesson continuation verifies exact accepted CPU-file/model/tokenizer SHA before
transferring weights. Checkpoints store portable CPU tensors, including tied model
storage, preserving the historical digest algorithm. Never change student weights
for portability. Exact recovery additionally requires the same engine/Torch,
Python/platform/thread/backend/device/GPU identity, optimization/data protocol and
saved selected-device CUDA RNG. Changed hardware or old checkpoints lacking that
receipt fail closed. Porting accepted weights into a new declared lesson explicitly
resets AdamW; it is not exact recovery. Hardware UUID and software equality are
necessary safeguards, not a promise of bit-exactness across arbitrary runtimes.

Local immutable checkpoints remain authoritative until a private durable snapshot
has copied bytes, matching checksums, strict tensor-only load and COMPLETED receipt
read back through the mount. No filesystem/FUSE atomicity guarantee is assumed.
A disconnection may lose work since the last verified snapshot. Partial snapshots
cannot recover; restoring uses a fresh directory and never overwrites a student or
accepted ledger. No credential or private binary enters Git/notebook output.
Colab notebook installs a pinned commit, uses private Drive access and records actual
CUDA smoke tests plus accepted-parent candidate-only continuity. Free GPU allocation
and Google authorization may be unavailable. Actual GPU evidence is a separate
acceptance requirement; detection or CPU-only skips do not satisfy it. No paid job.
