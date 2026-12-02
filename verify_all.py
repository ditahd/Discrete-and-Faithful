#!/usr/bin/env python3
"""Master verifier for the 3-pillar computational certificate suite.

Three independent verifiers, three unified certificate bundles (~1.75 GiB total):

  1. Pillar 1 (`exact_bernstein`)
     - Positivity verifier (`verify_exact.py`) — zero external dependencies (runs under stock `python3 -I -B`)
     - Derivation verifier (`verify_derivations.py`) — first-principles SymPy/FLINT re-derivation of all
       3,289 power-basis obligations directly from S, R, C, H + structural identities & `t_corner`
     Certificate : `certificates/exact_obligations.jsonl.gz` (226.68 MiB, 3,289 exact obligations)
                   + `certificates/exact_covers.json.gz` (boundary structural tables & census)
     Scope       : All 1,181 rational tensor-Bernstein obligations (small orders 3..9, canonical/sliver/corner
                   10..13, outer D_14..D_18, and Goldman exclusion on D_14) + all 2,108 algebraic-field
                   boundary obligations ((3,3)..(5,5) over Z and Z[sqrt(5)]).

  2. Pillar 2 (`cusp_collar`) — strict IEEE-754 C11 outward binary64 (`cusp_core.c`) + `engine/` & `globals/`
     Certificate : `certificates/cusp_boxes/*.sqlite` (1.5125 GiB across 9 order-range families `p10..p30_inf`, 1,470 boxes)
     Scope       : Unified `cusp-box-v1` / `CBV1` positivity (tree_pairs 377.1M rows, pair_cells,
                   multi_cells), deterministic path verification, Type-B polar sums, 256-bit global
                   domain-tiling + 4,410 `zeta[nu]` tail-chart bounds, Tits normal-form stars & 41,136
                   box Coxeter witnesses, outer prose premises (`D_14..D_18`), and global peripheral-collar
                   & overlap checks (`D_10..D_18`).

  3. Pillar 3 (`ball_strips`) — FLINT `arb` arbitrary-precision ball arithmetic
     Certificate : `certificates/strip_certs.sqlite` (16.54 MiB, 434 certificates)
     Scope       : All finite-order strip & cusp suites for p in {10..13}, q <= Q(p) (`strip` 116
                   triples, `cusp` 313 triples at orders 20 & 30, `branch` 313 triples, `family` 5 columns,
                   and exact `type_map` & `coverage`).

Usage:
    python3 -I -B verify_all.py --smoke --jobs 4
    python3 -I -B verify_all.py --exact --strips --jobs 8
    python3 -I -B verify_all.py --all --jobs 8
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_k, "1")

HERE = Path(__file__).resolve().parent
CERTS = HERE / "certificates"
VERIFIERS = HERE / "verifiers"


def _run(label: str, cmd: list[str], cwd: Path | None = None) -> dict:
    print(f"\n{'=' * 72}\n[{label}] {' '.join(cmd)}\n{'=' * 72}", flush=True)
    t0 = time.monotonic()
    p = subprocess.run(cmd, cwd=str(cwd) if cwd else None)
    dt = round(time.monotonic() - t0, 2)
    if p.returncode != 0:
        raise RuntimeError(f"Pillar {label} FAILED (exit {p.returncode}) after {dt}s")
    print(f"[{label}] PASS in {dt}s", flush=True)
    return {"pillar": label, "status": "PASS", "seconds": dt}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true", help="Fast end-to-end verification across all 3 pillars")
    ap.add_argument("--all", action="store_true", help="Full verification across all 3 pillars")
    ap.add_argument("--exact", action="store_true", help="Run Pillar 1 (exact_bernstein)")
    ap.add_argument("--cusp", action="store_true", help="Run Pillar 2 (cusp_collar)")
    ap.add_argument("--strips", action="store_true", help="Run Pillar 3 (ball_strips)")
    ap.add_argument("--skip-manifest", action="store_true", help="Skip SHA-256 manifest integrity check")
    ap.add_argument("--skip-derivations", action="store_true", help="Skip Pillar 1 symbolic matrix-to-polynomial re-derivation")
    ap.add_argument("--exact-python", default="/usr/bin/python3", help="Zero-dep stock Python for Pillar 1")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    if not any((args.all, args.exact, args.cusp, args.strips)):
        args.exact = args.cusp = args.strips = True
    if args.all:
        args.exact = args.cusp = args.strips = True

    exact_py = args.exact_python if Path(args.exact_python).exists() else sys.executable
    t0 = time.monotonic()
    results = []

    if not args.skip_manifest:
        results.append(_run("Manifest-SHA256", [exact_py, "-I", "-B", str(HERE / "tools/build_manifest.py"), "--check"]))

    if args.exact:
        cmd = [
            exact_py, "-I", "-B",
            str(VERIFIERS / "exact_bernstein/verify_exact.py"),
            str(CERTS / "exact_obligations.jsonl.gz"),
            "--covers", str(CERTS / "exact_covers.json.gz"),
            "--jobs", str(args.jobs),
        ]
        if args.smoke:
            cmd.extend(["--suite", "boundary_35"])
        results.append(_run("Pillar-1a-exact_bernstein", cmd))

        if not args.skip_derivations:
            dcmd = [
                sys.executable, "-I", "-B",
                str(VERIFIERS / "exact_bernstein/verify_derivations.py"),
                "--bundle", str(CERTS / "exact_obligations.jsonl.gz"),
                "--covers", str(CERTS / "exact_covers.json.gz"),
                "--jobs", str(args.jobs),
                "--smoke" if args.smoke else "--all",
            ]
            results.append(_run("Pillar-1b-exact_derivations", dcmd))

    if args.cusp:
        cmd = [
            sys.executable, "-I", "-B",
            str(VERIFIERS / "cusp_collar/verify_cusp.py"),
            "--certs-dir", str(CERTS / "cusp_boxes"),
            "--globals",
            "--jobs", str(args.jobs),
        ]
        cmd.append("--smoke" if args.smoke else "--all")
        results.append(_run("Pillar-2-cusp_collar", cmd))

    if args.strips:
        cmd = [
            sys.executable, "-I", "-B",
            str(VERIFIERS / "ball_strips/verify_strips.py"),
            "--db", str(CERTS / "strip_certs.sqlite"),
            "--jobs", str(args.jobs),
        ]
        cmd.append("--smoke" if args.smoke else "--all")
        results.append(_run("Pillar-3-ball_strips", cmd))

    elapsed = round(time.monotonic() - t0, 2)
    full_unfiltered = (
        args.exact and args.cusp and args.strips
        and not args.smoke and not args.skip_manifest and not args.skip_derivations
    )
    status = (
        "ALL_REQUESTED_PILLARS_VERIFIED"
        if full_unfiltered
        else ("SMOKE_TEST_PASS" if args.smoke else "PARTIAL_VERIFICATION_PASS")
    )
    report = {
        "schema": "preferred-interval-suite-v1",
        "status": status,
        "full_unfiltered": full_unfiltered,
        "smoke": args.smoke,
        "wall_seconds": elapsed,
        "pillars": results,
    }
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"\n{status} in {elapsed:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
