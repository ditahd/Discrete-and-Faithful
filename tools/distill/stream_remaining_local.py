#!/usr/bin/env python3
"""Stream all remaining cusp .tar.gz archives locally (READ-ONLY) into distilled/.

NEVER modifies or deletes any file in --assets-dir.
Resumes cleanly using distilled/checkpoint.jsonl.
"""
import argparse, json, shutil, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stream_cusp import process_cusp_asset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--assets-dir", type=Path, required=True, help="Read-only directory containing .tar.gz assets")
    ap.add_argument("--distilled", type=Path, required=True)
    ap.add_argument("--straddle-dir", type=Path, required=True)
    ap.add_argument("--zstd-level", type=int, default=9)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--min-free-gib", type=float, default=5.0)
    args = ap.parse_args()

    release = json.loads((args.repo / "manifests/release-v1.json").read_bytes())
    ckpt_path = args.distilled / "checkpoint.jsonl"
    done = set()
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["asset"])

    # Order remaining cusp archives by ascending family size so smallest finish first
    fam_order = ["pB10", "pB11", "pB12", "pB13", "s14", "s15", "s16", "gen30", "small"]
    remaining = [
        a for a in release["assets"]
        if a["group"] in fam_order and a["name"] not in done
    ]
    remaining.sort(key=lambda a: (fam_order.index(a["group"]), a["name"]))

    print(f"Already completed: {len(done)} assets. Remaining cusp assets: {len(remaining)}", flush=True)
    for a in remaining:
        p = args.assets_dir / a["name"]
        if not p.is_file():
            raise FileNotFoundError(f"Missing local archive: {p}")

    t_all = time.monotonic()
    for idx, asset in enumerate(remaining, 1):
        free_gib = shutil.disk_usage(args.distilled).free / 2**30
        if free_gib < args.min_free_gib:
            raise RuntimeError(f"Disk floor hit before {asset['name']}: {free_gib:.2f} GiB < {args.min_free_gib} GiB")
        tar_path = args.assets_dir / asset["name"]
        print(f"[{idx}/{len(remaining)}] Streaming {asset['name']} ({asset['bytes']/1e9:.2f} GB, free={free_gib:.2f} GiB)...", flush=True)
        summary = process_cusp_asset(
            args.repo,
            tar_path,
            asset,
            args.distilled,
            args.straddle_dir,
            zstd_level=args.zstd_level,
            workers=args.workers,
        )
        # Strictly NEVER unlink tar_path (--keep-tar always enforced)
        with ckpt_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(summary) + "\n")
        print(
            f"  DONE {asset['name']} in {summary['seconds']}s | "
            f"banks_dropped={summary['dropped_bank_bytes']/1e6:.0f}MB | "
            f"weights={summary['raw_weight_bytes']/1e6:.0f}->{summary['packed_weight_bytes']/1e6:.0f}MB | "
            f"finalized={summary['cases_finalized']} strad={summary['cases_straddling_out']} | "
            f"free={summary['free_gib']:.2f} GiB",
            flush=True,
        )

    print(f"ALL {len(remaining)} REMAINING CUSP ARCHIVES STREAMED IN {time.monotonic() - t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
