#!/usr/bin/env python3
"""Generate DISTILLATION_REPORT.json and SHA256SUMS.distilled for the Stage 1 bundle."""
import hashlib, json, sqlite3, time
from pathlib import Path


def sha256_file(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dir_size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    repo = root / "repo"
    dist = root / "distilled"

    rel = json.loads((repo / "manifests/release-v1.json").read_bytes())
    ckpt = [json.loads(l) for l in (dist / "checkpoint.jsonl").read_text().splitlines() if l.strip()]
    by_asset = {r["asset"]: r for r in ckpt}
    assert len(by_asset) == 36
    assert sum(r["files"] for r in by_asset.values()) == rel["files"]
    assert sum(r["payload_bytes"] for r in by_asset.values()) == rel["payload_bytes"]

    families = {}
    total_basic_rows = 0
    for fam, exp_n in sorted(rel["corpus"]["cusp_family_counts"].items()):
        mpath = dist / "cusp_meta" / f"{fam}.sqlite"
        wpath = dist / "cusp_weights" / f"{fam}.sqlite"
        mcon = sqlite3.connect(str(mpath))
        wcon = sqlite3.connect(str(wpath))
        mc = mcon.execute("SELECT COUNT(DISTINCT case_id) FROM files").fetchone()[0]
        wc, rows, raw_npz, raw_jsonl = wcon.execute(
            "SELECT COUNT(*), SUM(total_rows), SUM(raw_npz_bytes), SUM(raw_jsonl_bytes) FROM case_weights"
        ).fetchone()
        mcon.close()
        wcon.close()
        assert mc == exp_n and wc == exp_n
        total_basic_rows += rows
        families[fam] = {
            "cases": wc,
            "basic_rows": rows,
            "meta_sqlite_bytes": mpath.stat().st_size,
            "weights_sqlite_bytes": wpath.stat().st_size,
            "raw_weight_npz_bytes": raw_npz,
            "raw_weight_jsonl_bytes": raw_jsonl,
        }

    cas_files = list((dist / "code_cas").glob("*.py"))
    report = {
        "schema": "preferred-interval-stage1-distilled-v1",
        "source_release": "ditahd/Discrete-and-Faithful@0.1.0-prelim",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_census": {
            "archives": 36,
            "files": rel["files"],
            "compressed_bytes": rel["asset_bytes"],
            "extracted_bytes": rel["payload_bytes"],
            "cusp_cases": 1470,
        },
        "distilled_census": {
            "total_bytes": dir_size(dist),
            "base_bytes": dir_size(dist / "base"),
            "code_cas_files": len(cas_files),
            "code_cas_bytes": dir_size(dist / "code_cas"),
            "cusp_meta_bytes": dir_size(dist / "cusp_meta"),
            "cusp_weights_bytes": dir_size(dist / "cusp_weights"),
            "total_basic_rows": total_basic_rows,
            "weight_layout": "v2_columnar_byte_shuffled_float64_zstd9",
            "bit_exact_weights": True,
            "banks_dropped_bytes": sum(r.get("dropped_bank_bytes", 0) for r in by_asset.values()),
            "banks_dropped_files": sum(r.get("dropped_bank_files", 0) for r in by_asset.values()),
        },
        "families": families,
    }
    report_path = dist / "DISTILLATION_REPORT.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    # Hash all primary distilled files (SQLites, checkpoint, report)
    sum_lines = []
    targets = (
        sorted((dist / "cusp_meta").glob("*.sqlite"))
        + sorted((dist / "cusp_weights").glob("*.sqlite"))
        + [dist / "checkpoint.jsonl", report_path]
    )
    for p in targets:
        relp = p.relative_to(dist).as_posix()
        sum_lines.append(f"{sha256_file(p)}  {relp}")
    (dist / "SHA256SUMS.distilled").write_text("\n".join(sum_lines) + "\n")
    print(f"Wrote {report_path} and SHA256SUMS.distilled ({len(sum_lines)} entries)")
    print(f"Total distilled bytes: {report['distilled_census']['total_bytes'] / 1e9:.3f} GB")


if __name__ == "__main__":
    main()
