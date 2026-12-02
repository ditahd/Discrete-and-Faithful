#!/usr/bin/env python3
"""Pillar 1 Companion: First-principles symbolic derivation verifier for all 3,289 obligations.

While `verify_exact.py` certifies every Bernstein/orthant positivity proof in
`certificates/exact_obligations.jsonl.gz` with ZERO third-party dependencies, this
companion verifier closes the derivation trust boundary: starting directly from the exact
3x3 Coxeter reflection matrices S, R, C and Hermitian form H, it re-derives every cleared
primitive Z and Z[sqrt(5)] polynomial slice across all 16 suites (3,289 obligations) and
asserts exact canonical monomial-by-monomial identity against the shipped certificate bundle.

Also re-verifies:
  - All 74 domain-free structural matrix identities + 21-variable rank-two determinant
    identity + 9 interpolation/endpoint identities (`derivations/kernels.py`)
  - Cyclotomic angle isolation and residue covers for p = 3..13
  - Weighted pair determinant identity, tr(SRC), piece consistency/covers, and the
    (13, 13) corner Y-divisibility & forced-multiplier lemma (`t_corner`)
  - All exact Coxeter-word identities, Hermitian symmetry, structural identities, and
    Bron-Kerbosch maximal-clique incidence for all 6 algebraic boundary families (3,3)..(5,5)

Usage:
    .venv/bin/python -I -B verifiers/exact_bernstein/verify_derivations.py --smoke --jobs 4
    .venv/bin/python -I -B verifiers/exact_bernstein/verify_derivations.py --all --jobs 8
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_k, "1")

try:
    import flint as _flint
    _flint.ctx.threads = 1
except ImportError:
    pass

if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

DEFAULT_BUNDLE = HERE.parents[1] / "certificates" / "exact_obligations.jsonl.gz"
DEFAULT_COVERS = HERE.parents[1] / "certificates" / "exact_covers.json.gz"

ALL_SUITES = (
    "goldman_exclusion_14",
    "boundary_33",
    "boundary_34",
    "boundary_44",
    "boundary_35",
    "boundary_45",
    "boundary_55",
    "small_orders_3_9",
    "family_corner_13",
    "outer_14",
    "outer_15",
    "outer_16",
    "outer_18",
    "strip_sliver_10_12",
    "family_sliver_10_12",
    "canonical_10_13",
)

SMOKE_SUITES = ("goldman_exclusion_14", "boundary_35")


def _require(ok: bool, msg: str = "derivation mismatch") -> None:
    if not ok:
        raise RuntimeError(msg)


def _canonical_digest(rec: dict[str, Any]) -> str:
    """Compute canonical SHA-256 digest of (d, domain, ring, strict, excluded_*, sorted slices)."""
    h = hashlib.sha256()
    header = {
        "d": int(rec["d"]),
        "domain": str(rec["domain"]),
        "ring": str(rec.get("ring", "Z")),
        "strict": bool(rec["strict"]),
        "excluded_upper": [int(v) for v in rec.get("excluded_upper", [])],
        "excluded_lower": [int(v) for v in rec.get("excluded_lower", [])],
    }
    h.update(json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    for sl in sorted(rec["slices"], key=lambda s: int(s["k"])):
        shape = [int(v) for v in sl["shape"]] if "shape" in sl else None
        terms = sorted(sl["terms"], key=lambda t: t[:-1])
        h.update(json.dumps([int(sl["k"]), shape, terms], separators=(",", ":")).encode("utf-8"))
    return h.hexdigest()


def _run_job(task: tuple[str, Any, dict[str, Any] | None]) -> tuple[str, str, dict[str, str], dict[str, Any]]:
    t0 = time.monotonic()
    suite, arg, cert = task
    from derivations import boundary, canonical_10_13, kernels, outer_14_18

    meta: dict[str, Any] = {}
    if suite == "small_orders_3_9":
        derived = kernels.derive_small_orders_3_9()
        label = suite
    elif suite == "canonical_10_13":
        p_val = int(arg)
        derived = canonical_10_13.derive_canonical_p(p_val)
        label = f"canonical_10_13[p={p_val}]"
    elif suite == "strip_sliver_10_12":
        p_val = int(arg)
        derived = canonical_10_13.derive_strip_sliver_p(p_val)
        label = f"strip_sliver_10_12[p={p_val}]"
    elif suite == "family_sliver_10_12":
        p_val = int(arg)
        derived = canonical_10_13.derive_family_sliver_p(p_val)
        label = f"family_sliver_10_12[p={p_val}]"
    elif suite == "family_corner_13":
        derived = canonical_10_13.derive_family_corner_13()
        label = suite
    elif suite.startswith("outer_"):
        derived = outer_14_18.derive_outer_suite(suite)
        label = suite
    elif suite == "goldman_exclusion_14":
        derived = outer_14_18.derive_goldman_exclusion_14()
        label = suite
    elif suite.startswith("boundary_"):
        key = suite.split("_", 1)[1]
        _require(cert is not None, f"missing boundary table for {suite}")
        derived, meta = boundary.derive_boundary_suite(key, cert)  # type: ignore[arg-type]
        label = suite
    else:
        raise ValueError(f"unknown suite {suite}")

    digests = {oid: _canonical_digest(rec) for oid, rec in derived.items()}
    meta["seconds"] = round(time.monotonic() - t0, 2)
    return suite, label, digests, meta


def _build_tasks(suites: list[str], boundary_tables: dict[str, Any]) -> list[tuple[str, Any, dict[str, Any] | None]]:
    tasks: list[tuple[str, Any, dict[str, Any] | None]] = []
    for suite in suites:
        if suite == "canonical_10_13":
            for p_val in (10, 11, 12, 13):
                tasks.append((suite, p_val, None))
        elif suite in ("strip_sliver_10_12", "family_sliver_10_12"):
            for p_val in (10, 11, 12):
                tasks.append((suite, p_val, None))
        elif suite.startswith("boundary_"):
            key = suite.split("_", 1)[1]
            tasks.append((suite, key, boundary_tables[key]))
        else:
            tasks.append((suite, None, None))
    return tasks


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    ap.add_argument("--covers", type=Path, default=DEFAULT_COVERS)
    ap.add_argument("--suite", action="append", choices=ALL_SUITES)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.monotonic()
    if args.all:
        target_suites = list(ALL_SUITES)
    elif args.suite:
        target_suites = list(dict.fromkeys(args.suite))
    elif args.smoke:
        target_suites = list(SMOKE_SUITES)
    else:
        target_suites = list(ALL_SUITES)

    # 1. Run exact domain-free structural identities and corner lemmas
    from derivations import canonical_10_13, kernels

    st_rep = kernels.uniform_structural_checks()
    ang_rep = kernels.angle_and_residue_checks()
    can_rep = canonical_10_13.canonical_structural_checks()
    print(
        f"[structural] PASS {st_rep['count']} matrix + rank-two + {st_rep['additional_identities']} interpolation "
        f"+ p=3..13 cyclotomic/cover + t_corner identities in {time.monotonic() - t0:.1f}s",
        flush=True,
    )

    # 2. Stream shipped certificate bundle into lightweight canonical SHA-256 digests
    t_idx = time.monotonic()
    bundle_path = args.bundle.resolve()
    covers_path = args.covers.resolve()
    with gzip.open(covers_path, "rt", encoding="utf-8") as fh:
        covers_data = json.load(fh)
    boundary_tables = covers_data["boundary_tables"]

    target_set = set(target_suites)
    shipped_by_suite: dict[str, dict[str, str]] = {s: {} for s in target_suites}
    n_indexed = 0
    with gzip.open(bundle_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            s_line = line.strip()
            if not s_line:
                continue
            rec = json.loads(s_line)
            s_name = rec["suite"]
            if s_name in target_set:
                oid = rec["id"]
                _require(oid not in shipped_by_suite[s_name], f"duplicate shipped obligation {s_name}/{oid}")
                shipped_by_suite[s_name][oid] = _canonical_digest(rec)
                n_indexed += 1
    print(
        f"[bundle] indexed {n_indexed} shipped obligations across {len(target_suites)} suite(s) "
        f"in {time.monotonic() - t_idx:.1f}s",
        flush=True,
    )

    # 3. Re-derive in parallel and assert exact canonical monomial-by-monomial identity
    tasks = _build_tasks(target_suites, boundary_tables)
    matched_by_suite: dict[str, set[str]] = {s: set() for s in target_suites}
    task_reports: list[dict[str, Any]] = []

    def check_result(suite: str, label: str, digests: dict[str, str], meta: dict[str, Any]) -> None:
        shipped_map = shipped_by_suite[suite]
        for oid, dig in digests.items():
            _require(oid not in matched_by_suite[suite], f"duplicate derived obligation {suite}/{oid}")
            _require(oid in shipped_map, f"derived obligation missing from bundle: {suite}/{oid}")
            _require(dig == shipped_map[oid], f"exact monomial mismatch in {suite}/{oid}")
            matched_by_suite[suite].add(oid)
        task_reports.append({"task": label, "suite": suite, "obligations": len(digests), **meta})
        print(f"[derive] PASS {label:22s}: {len(digests):4d} exact polynomial matches in {meta['seconds']:.1f}s", flush=True)

    if args.jobs > 1 and len(tasks) > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=min(args.jobs, len(tasks))) as pool:
            for suite, label, digests, meta in pool.imap_unordered(_run_job, tasks, chunksize=1):
                check_result(suite, label, digests, meta)
    else:
        for t in tasks:
            check_result(*_run_job(t))

    # 4. Assert 1-to-1 exhaustiveness for every target suite (zero unverified shipped records)
    total_matched = 0
    for suite in target_suites:
        got_ids = matched_by_suite[suite]
        want_ids = set(shipped_by_suite[suite])
        _require(got_ids == want_ids, f"{suite}: ID mismatch (missing={len(want_ids - got_ids)}, extra={len(got_ids - want_ids)})")
        total_matched += len(got_ids)

    if len(target_suites) == len(ALL_SUITES):
        _require(total_matched == 3289, f"expected 3289 total obligations, matched {total_matched}")

    elapsed = round(time.monotonic() - t0, 2)
    task_reports.sort(key=lambda r: r["task"])
    report = {
        "status": "ALL_DERIVATIONS_VERIFIED",
        "suites": target_suites,
        "obligations_matched": total_matched,
        "structural": st_rep,
        "angles_3_9": ang_rep,
        "canonical_10_13": can_rep,
        "tasks": task_reports,
        "wall_seconds": elapsed,
    }
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        f"\nALL PASS (exact derivations): {total_matched} / {total_matched} obligations across "
        f"{len(target_suites)} suite(s) identically derived from S, R, C, H in {elapsed:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
