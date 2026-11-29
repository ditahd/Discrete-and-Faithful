# 0.2.0

Lossless bank-free distillation of the `0.1.0-prelim` verification bundle:
reduces the release from **36 archives / 42.03 GB compressed / 54.19 GB and
1,730,566 files extracted** down to **9 archives / 9.15 GB** while preserving
100% of the mathematical witnesses bit-for-bit.

- **24.49 GB of pre-baked `.npz` Taylor-model banks dropped** (`tm_sources*.npz`,
  `tm_ext*.npz`, 2,406 files). Rebuilding them fresh from `box.json` on CPython
  `3.11.15` + `numpy==2.4.6` deterministically reproduces the banks in ~8–36 s
  per case.
- **19.16 GB across 1,654,263 BASIC weight files compacted to 7.0 GB** across 9
  per-family SQLite databases (`distilled/cusp_weights/<family>.sqlite`): strips
  redundant `source_pairs` (`= keys[row_ids]`), repeated per-batch `exponents`,
  informative-only `margin`, and 1.65M ZIP headers; stores `row_ids` (`uint32`),
  `accepted_methods` (`uint8`), and bit-exact `float64` `(wa, wb, gamma)` in a
  columnar byte-shuffled `zstd -9` layout (`377,118,850` rows across all 1,470
  cusp cases).
- **9.56 GB of cusp stage JSONs compacted to 1.5 GB** (`distilled/cusp_meta/*.sqlite`,
  `zstd -9` blobs bound to original member SHA-256s).
- **47,239 `.py` files (305 MB) deduplicated to 1.3 MB** in `distilled/code_cas/`.
- **All non-cusp suites intact in 69 MB** (`distilled/base/`): runs `three-three-n`,
  `outer`, `exact`, and `small` directly via `verify.py --data-root distilled/base`.
- New entry points `tools/fetch_distilled.py`, `verify_distilled.py`, and
  `tools/distill/` (reproducible streaming distillation from `0.1.0-prelim`).
- Full backwards compatibility with `0.1.0-prelim` (`manifests/release-v1.json`,
  `SHA256SUMS.assets`, `tools/fetch_assets.py`, `verify.py` preserved unchanged).

---

# 0.1.0-prelim

Preliminary release of the certificates and verifiers for the computer-assisted
parts of a proof of Schwartz's preferred-interval conjecture for complex
hyperbolic triangle groups of finite orders 3 ≤ p ≤ q ≤ n.

- 36 archives, 42.0 GB compressed, 54.2 GB and 1,730,566 files extracted.
  `SHA256SUMS.assets` lists the archive hashes; the repository's manifests bind
  the size and SHA-256 of every extracted file.
- 1,470 cusp cases: `gen30` 80 and `small` 454 (p ≥ 18), `s16` 225 (p = 16, 17),
  `s15` 136, `s14` 172, `pB10`–`pB13` 18, 93, 139, 153 (p = 10–13, q > Q(p)).
- For p = 10–13 with q ≤ Q(p): 116 [S], 313 [C] and 313 branch certificates,
  4 [F] families and [F13].
- 895 exact and 156 outer obligations; peripheral, overlap and main-text checks;
  the `A_ref` computations for 3 ≤ p ≤ 9; a separate (3,3,n) certificate.
- One entry point, `verify.py` (CPython 3.11.15, hash-locked dependencies).

Not refereed and not a formal proof. The written arguments are not included; a
Lean formalization is in progress. See the README for scope and instructions.
