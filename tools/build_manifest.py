#!/usr/bin/env python3
"""Build or verify MANIFEST.json with exact SHA-256 digests and byte sizes for all
three verifiers and all three certificate bundles.

Usage:
    python3 -I -B tools/build_manifest.py          # write MANIFEST.json
    python3 -I -B tools/build_manifest.py --check  # verify every digest & file set
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def record(p: Path) -> dict:
    return {
        "path": str(p.relative_to(ROOT)),
        "bytes": p.stat().st_size,
        "sha256": sha256_file(p),
    }


def collect_files() -> tuple[list[Path], list[Path], list[Path], list[Path]]:
    certs_p1 = sorted((ROOT / "certificates").glob("exact_*.gz"))
    certs_p2 = sorted((ROOT / "certificates/cusp_boxes").glob("*.sqlite"))
    certs_p3 = [ROOT / "certificates/strip_certs.sqlite"]
    verifiers = [
        p
        for p in sorted((ROOT / "verifiers").rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".dylib", ".so")
    ]
    top_level = [ROOT / "verify_all.py", ROOT / "README.md", ROOT / "tools/build_manifest.py"]
    return certs_p1, certs_p2, certs_p3, top_level + verifiers


def check_manifest() -> int:
    manifest_path = ROOT / "MANIFEST.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"MANIFEST.json not found at {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected: dict[str, dict] = {}
    for section in manifest["certificates"].values():
        for entry in section:
            expected[entry["path"]] = entry
    for entry in manifest["verifiers"]:
        expected[entry["path"]] = entry

    certs_p1, certs_p2, certs_p3, code_files = collect_files()
    actual_paths = {str(p.relative_to(ROOT)) for p in certs_p1 + certs_p2 + certs_p3 + code_files}
    # Also ensure no unlisted files exist anywhere under certificates/ or verifiers/
    all_cert_files = {
        str(p.relative_to(ROOT))
        for p in (ROOT / "certificates").rglob("*")
        if p.is_file()
    }
    extra_certs = all_cert_files - actual_paths
    if extra_certs:
        raise RuntimeError(f"Unlisted files under certificates/: {sorted(extra_certs)}")
    if actual_paths != set(expected):
        missing = sorted(set(expected) - actual_paths)
        extra = sorted(actual_paths - set(expected))
        raise RuntimeError(f"Manifest file set mismatch: missing={missing}, extra={extra}")

    t0 = time.monotonic()
    total_bytes = 0
    for rel, entry in sorted(expected.items()):
        p = ROOT / rel
        sz = p.stat().st_size
        if sz != entry["bytes"]:
            raise RuntimeError(f"Size mismatch for {rel}: got {sz}, expected {entry['bytes']}")
        dig = sha256_file(p)
        if dig != entry["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {rel}: got {dig}, expected {entry['sha256']}")
        total_bytes += sz
    dt = round(time.monotonic() - t0, 2)
    print(f"[manifest] PASS {len(expected)} files verified ({total_bytes / 1024**3:.4f} GiB) in {dt:.2f}s", flush=True)
    return 0


def build_manifest() -> int:
    certs_p1, certs_p2, certs_p3, code_files = collect_files()
    p1_entries = [record(p) for p in certs_p1]
    p2_entries = [record(p) for p in certs_p2]
    p3_entries = [record(p) for p in certs_p3]
    v_entries = [record(p) for p in code_files]

    p1_b = sum(e["bytes"] for e in p1_entries)
    p2_b = sum(e["bytes"] for e in p2_entries)
    p3_b = sum(e["bytes"] for e in p3_entries)
    v_b = sum(e["bytes"] for e in v_entries)
    tot_b = p1_b + p2_b + p3_b + v_b

    manifest = {
        "schema": "preferred-interval-manifest-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "summary": {
            "total_bytes": tot_b,
            "total_gib": round(tot_b / (1024**3), 4),
            "pillar_1_exact_bernstein": {
                "schema": "exact-bernstein-v1",
                "bytes": p1_b,
                "mib": round(p1_b / (1024**2), 2),
                "obligations": 3289,
                "rational_obligations": 1181,
                "boundary_algebraic_obligations": 2108,
                "rings": ["Z", "Z[sqrt5]"],
            },
            "pillar_2_cusp_collar": {
                "schema": "cusp-box-v1",
                "bytes": p2_b,
                "gib": round(p2_b / (1024**3), 4),
                "families": len(p2_entries),
                "cases": 1470,
                "basic_rows": 377118850,
                "blocks": ["tree_pairs", "pair_cells", "multi_cells", "path", "polar", "coverage", "globals"],
            },
            "pillar_3_ball_strips": {
                "schema": "ball-strip-v1",
                "bytes": p3_b,
                "mib": round(p3_b / (1024**2), 2),
                "certificates": 434,
                "kinds": ["strip(116)", "cusp(313, ord 20 & 30)", "family(5, p=10..13)", "branch(313)", "type_map+coverage"],
            },
            "verifiers_and_docs": {
                "files": len(v_entries),
                "bytes": v_b,
                "kib": round(v_b / 1024, 1),
            },
        },
        "certificates": {
            "pillar_1_exact_bernstein": p1_entries,
            "pillar_2_cusp_collar": p2_entries,
            "pillar_3_ball_strips": p3_entries,
        },
        "verifiers": v_entries,
    }

    out = ROOT / "MANIFEST.json"
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    print(f"  Pillar 1 (exact_bernstein) : {p1_b / 1024**2:7.2f} MiB ({len(p1_entries)} files, 3,289 obligations)")
    print(f"  Pillar 2 (cusp_collar)     : {p2_b / 1024**2:7.2f} MiB ({len(p2_entries)} SQLites, 1,470 boxes + global coverage)")
    print(f"  Pillar 3 (ball_strips)     : {p3_b / 1024**2:7.2f} MiB ({len(p3_entries)} SQLite, 434 certs)")
    print(f"  Verifiers + docs           : {v_b / 1024:7.1f} KiB ({len(v_entries)} files)")
    print(f"  TOTAL                      : {tot_b / 1024**3:7.4f} GiB ({tot_b:,} bytes)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="Verify all file sizes and SHA-256 digests against MANIFEST.json")
    args = ap.parse_args()
    return check_manifest() if args.check else build_manifest()


if __name__ == "__main__":
    raise SystemExit(main())
