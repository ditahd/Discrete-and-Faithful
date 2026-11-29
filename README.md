# Preferred interval for complex hyperbolic triangle groups: certificates and verifiers

Release `0.2.0` (distilled bank-free bundle; supersedes `0.1.0-prelim` for practical verification while keeping full backwards compatibility with `0.1.0-prelim`).

This repository holds the verification entry points, adapters, case catalog and
manifests for the computer-assisted parts of a proof of Schwartz's
preferred-interval conjecture for complex hyperbolic triangle groups of finite
orders.

- **Release `0.2.0` (recommended):** **9 assets, 9.15 GB total** (`distilled/`),
  preserving 100% of the mathematical witnesses losslessly (bit-exact `float64`
  multipliers, all 1,470 cusp subdivision trees, all 377,118,850 BASIC rows, all
  non-cusp exact/interval suites, and SHA-256-deduplicated native engines). The
  24.49 GB of pre-baked `.npz` Taylor-model banks are dropped because rebuilding
  them fresh from `box.json` reproduces the original banks deterministically in
  ~8–36 s per case.
- **Release `0.1.0-prelim` (archival):** 36 `.tar.gz` archives (42.0 GB
  compressed, 54.2 GB and 1,730,566 files extracted) with pre-baked Taylor banks
  included; every extracted file is bound to `manifests/release-v1.json`.

**Status.** Preliminary and not refereed. This is not a formal proof: the written
arguments are not part of this release, and a Lean formalization is in progress.

## Statement and coverage

For integers 3 ≤ p ≤ q ≤ n with 1/p + 1/q + 1/n < 1: along the one-parameter
family of complex hyperbolic representations of the (p,q,n) triangle group, the
representation is discrete and faithful at every point of the closed preferred
interval, its parabolic endpoint included. The table lists the computer-checked
parts for each range of the smallest order p; Q(p) = 25, 17, 14, 13 for
p = 10, 11, 12, 13.

| Smallest order | Computer-checked parts | Size |
|---|---|---|
| p ≥ 18 | cusp strip (families `gen30`, `small`); outer interval; peripheral sums; overlap | 80 + 454 boxes; 39 outer obligations |
| p = 16, 17 | cusp strip (`s16`); outer interval; peripheral sums; overlap; main-text constants | 225 boxes; 39 outer obligations |
| p = 15 | cusp strip (`s15`); same global checks | 136 boxes; 39 outer obligations |
| p = 14 | cusp strip (`s14`); same global checks | 172 boxes; 39 outer obligations |
| p = 10–13, q > Q(p) | cusp strip with polar sums (`pB10`–`pB13`); peripheral sums; overlap; main-text checks | 18 + 93 + 139 + 153 boxes |
| p = 10–13, q ≤ Q(p) | canonical cell [N]; Type A strip [S]; Type B cusp [C]; families [F] and [F13] | 116 S, 313 C and 313 branch certificates, 4 F, 1 F13; 895 exact obligations |
| 3 ≤ p ≤ 9 | `A_ref` computations: common premises on a catalogue of domains; low-order boundary families | 129 domains; 5 families |
| (3,3,n), n ≥ 4 | separate exact certificate and geometric-input audit | one certificate |

The verifiers re-check stored certificates of explicit finite statements:
positivity of Hermitian matrix polynomials on parameter boxes (validated Taylor
models with outward-rounded ball or interval arithmetic), exact rational and
integer polynomial inequalities, identities in Coxeter groups, and coverage of
each parameter domain by the certified boxes. That these statements imply the
theorem is the content of the written arguments. The written argument for
3 ≤ p ≤ 9 uses Parker–Wang–Xie, Theorem 1.6, as an external premise for (3,3,n);
the separate (3,3,n) certificate checks the computational premises of a direct
argument for that family. Infinite orders are not covered.

## Running the checks (`0.2.0` distilled bundle — recommended)

Requirements: Linux or macOS; CPython **3.11.15** (for example via
`uv python install 3.11.15`); about **12–15 GB** of free disk; and at least
3.5 GiB of free RAM.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install --require-hashes -r requirements-hashed.lock
.venv/bin/python -m pip install zstandard==0.25.0
```

Download, verify, and unpack the 9 `0.2.0` release assets (~9.15 GB total) into
`distilled/`:

```sh
.venv/bin/python -I -B tools/fetch_distilled.py --destination .
```

Run the official non-cusp suites directly against `distilled/base/` (69 MB):

```sh
.venv/bin/python -I -B verify.py --suite three-three-n --data-root distilled/base --output verification-output/33n
.venv/bin/python -I -B verify.py --suite outer --data-root distilled/base --output verification-output/outer
.venv/bin/python -I -B verify.py --suite exact --data-root distilled/base --output verification-output/exact
.venv/bin/python -I -B verify.py --suite small --smoke --data-root distilled/base --output verification-output/small-smoke
```

Run bank-free cusp verification (rebuilds `tm_sources64` and `tm_ext` in a fresh
temporary directory from `box.json`, checks all stages with assertions enabled):

```sh
.venv/bin/python -I -B verify_distilled.py --case pB10/b0000 --case gen30/b0073 --case s14/b0073
.venv/bin/python -I -B verify_distilled.py --smoke --jobs 4
```

## Running the archival `0.1.0-prelim` checks

All original `0.1.0-prelim` manifests (`manifests/release-v1.json`,
`SHA256SUMS.assets`) and tooling (`tools/fetch_assets.py`, `verify.py`) remain
intact. For the archival 42 GB / 54 GB full-bank release:

```sh
.venv/bin/python -I -B tools/fetch_assets.py --assets-dir assets --destination .
.venv/bin/python -I -B verify.py --suite all --output verification-output/full
```

Suites: `integrity`, `cusp`, `small`, `exact`, `outer`, `globals`, `audits`,
`three-three-n`, `all`. Only the unfiltered `--suite all` run reports
`ALL_RELEASE_NUMERICAL_CHECKS_PASSED`; anything narrower reports
`REQUESTED_SUBSET_PASSED`. Do not use `python -O`: the checks are assertions.

## Contents

- `verify_distilled.py` — bank-free verifier for the `0.2.0` distilled bundle
  (`distilled/`), supporting per-case checks, `--smoke`, and multi-core `--jobs`.
- `verify.py` — original `0.1.0-prelim` single-process entry point (also runs
  all non-cusp suites directly on `--data-root distilled/base`).
- `adapters/` — launches the native verifiers from the payload unchanged and
  replays retained BASIC multipliers, saved outer leaves and polar traces;
  `adapters/native/` holds the checkers of the saved tail, time and path stages
  for p ≥ 14 and the support replay for p = 14.
- `tools/` — download and unpacking (`fetch_distilled.py` for `0.2.0`,
  `fetch_assets.py` for `0.1.0-prelim`), `tools/distill/` (streaming distillation
  pipeline reproducing `0.2.0` from `0.1.0-prelim`), suite dispatch, whole-family
  audits, smoke selection, and `repack_assets.py`.
- `manifests/` — `release-v2.json` and `DISTILLATION_REPORT.json` (`0.2.0`),
  `release-v1.json`, `cases-v1.json`, and the 36 per-file manifests (`0.1.0-prelim`).
- `docs/verification.md`, `docs/formats.md` — suite details and data formats.
- `SHA256SUMS.assets.v2`, `SHA256SUMS.distilled`, `SHA256SUMS.assets`,
  `SHA256SUMS.repository` — checksums for `0.2.0`, `0.1.0-prelim`, and repository files.
