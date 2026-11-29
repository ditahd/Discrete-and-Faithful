#!/usr/bin/env python3
"""Stream-distill one inputs/originals .tar.gz asset without writing raw cusp JSONs to disk.

- Verifies full archive size + SHA-256 and every member size + SHA-256 against git manifests.
- Writes non-bNNNN files (~66 MB total across all 7 archives) verbatim into distilled/base/.
- Compresses every cusp bNNNN JSON/metadata file on the fly with zstd into distilled/cusp_meta/<family>.sqlite.
- Immediately unlinks the .tar.gz archive on success (unless --keep-tar is set).
"""
import argparse, gzip, hashlib, json, re, shutil, sqlite3, tarfile, time
from pathlib import Path, PurePosixPath
import zstandard as zstd

CUSP_ORIG_RE = re.compile(
    r"^payload/originals/Q3_P0_18_proof/(?:(?:p14|p15|p16|pB)/)?cusp/(gen30|small|s14|s15|s16|pB10|pB11|pB12|pB13)/(b\d{4})/(.+)$"
)


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def open_meta_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path))
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS files (
            case_id TEXT NOT NULL,
            filename TEXT NOT NULL,
            relpath TEXT NOT NULL,
            orig_bytes INTEGER NOT NULL,
            orig_sha256 TEXT NOT NULL,
            zstd_blob BLOB NOT NULL,
            PRIMARY KEY (case_id, filename)
        )
        """
    )
    return con


def safe_dest(root: Path, relpath: str) -> Path:
    p = PurePosixPath(relpath)
    if p.is_absolute() or ".." in p.parts or not p.parts or p.parts[0] != "payload":
        raise ValueError(f"Unsafe member path: {relpath}")
    dest = root / str(p)
    if not dest.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Path escape: {relpath}")
    return dest


def iter_manifest(repo: Path, asset: dict):
    mp = repo / asset["manifest"]
    if sha256_file(mp) != asset["manifest_sha256"]:
        raise ValueError(f"Manifest SHA-256 mismatch: {mp}")
    with gzip.open(mp, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def process_asset(repo: Path, tar_path: Path, asset: dict, distilled: Path, zstd_level: int = 9) -> dict:
    if tar_path.stat().st_size != asset["bytes"]:
        raise ValueError(f"Size mismatch for {tar_path.name}")
    if sha256_file(tar_path) != asset["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {tar_path.name}")

    base_root = distilled / "base"
    meta_dir = distilled / "cusp_meta"
    base_root.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    cctx = zstd.ZstdCompressor(level=zstd_level, threads=4)
    dbs: dict[str, sqlite3.Connection] = {}
    pending_rows: dict[str, list[tuple]] = {}

    def flush(fam: str):
        rows = pending_rows.get(fam)
        if not rows:
            return
        con = dbs[fam]
        con.executemany(
            "INSERT OR REPLACE INTO files (case_id, filename, relpath, orig_bytes, orig_sha256, zstd_blob) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            rows,
        )
        con.commit()
        rows.clear()

    expected = iter_manifest(repo, asset)
    t0 = time.monotonic()
    total_files = 0
    total_bytes = 0
    base_files = 0
    base_bytes = 0
    meta_files = 0
    meta_raw_bytes = 0
    meta_zstd_bytes = 0

    try:
        with tarfile.open(tar_path, "r|*") as tf:
            for member in tf:
                tf.members.clear()
                row = next(expected, None)
                if row is None or member.name != row["path"] or member.size != row["bytes"] or not member.isfile():
                    raise ValueError(f"Manifest mismatch at {member.name}")
                stream = tf.extractfile(member)
                data = stream.read()
                if len(data) != row["bytes"]:
                    raise ValueError(f"Short read for {member.name}")
                digest = hashlib.sha256(data).hexdigest()
                if digest != row["sha256"]:
                    raise ValueError(f"Member SHA-256 mismatch for {member.name}")

                m = CUSP_ORIG_RE.match(member.name)
                if m:
                    fam, case_id, fname = m.group(1), m.group(2), m.group(3)
                    if fam not in dbs:
                        dbs[fam] = open_meta_db(meta_dir / f"{fam}.sqlite")
                        pending_rows[fam] = []
                    blob = cctx.compress(data)
                    pending_rows[fam].append((case_id, fname, member.name, len(data), digest, blob))
                    meta_files += 1
                    meta_raw_bytes += len(data)
                    meta_zstd_bytes += len(blob)
                    if len(pending_rows[fam]) >= 64:
                        flush(fam)
                else:
                    dest = safe_dest(base_root, member.name)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(data)
                    base_files += 1
                    base_bytes += len(data)

                total_files += 1
                total_bytes += len(data)

        if next(expected, None) is not None or total_files != asset["files"] or total_bytes != asset["payload_bytes"]:
            raise ValueError(f"Census mismatch for {asset['name']}")
        for fam in list(dbs.keys()):
            flush(fam)
            dbs[fam].execute("PRAGMA wal_checkpoint(TRUNCATE)")
            dbs[fam].close()
    except Exception:
        for con in dbs.values():
            con.close()
        raise

    dt = time.monotonic() - t0
    return {
        "asset": asset["name"],
        "group": asset["group"],
        "files": total_files,
        "payload_bytes": total_bytes,
        "base_files": base_files,
        "base_bytes": base_bytes,
        "meta_files": meta_files,
        "meta_raw_bytes": meta_raw_bytes,
        "meta_zstd_bytes": meta_zstd_bytes,
        "ratio": round(meta_raw_bytes / max(meta_zstd_bytes, 1), 2) if meta_files else None,
        "seconds": round(dt, 2),
        "free_gib": round(shutil.disk_usage(distilled).free / 2**30, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("asset_name")
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--tmp-dir", type=Path, required=True)
    ap.add_argument("--distilled", type=Path, required=True)
    ap.add_argument("--zstd-level", type=int, default=9)
    ap.add_argument("--keep-tar", action="store_true")
    args = ap.parse_args()

    release = json.loads((args.repo / "manifests/release-v1.json").read_bytes())
    matches = [a for a in release["assets"] if a["name"] == args.asset_name]
    if len(matches) != 1:
        raise SystemExit(f"Unknown asset: {args.asset_name}")
    asset = matches[0]
    tar_path = args.tmp_dir / asset["name"]
    summary = process_asset(args.repo, tar_path, asset, args.distilled, zstd_level=args.zstd_level)
    if not args.keep_tar:
        tar_path.unlink()
    ckpt = args.distilled / "checkpoint.jsonl"
    with ckpt.open("a", encoding="utf-8") as f:
        f.write(json.dumps(summary) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
