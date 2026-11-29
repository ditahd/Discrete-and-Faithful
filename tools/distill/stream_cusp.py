#!/usr/bin/env python3
"""Stream-distill one cusp family .tar.gz archive (pB10..13, s14..16, gen30, small).

- Verifies archive size + SHA-256 and EVERY member's size + SHA-256 against git manifests.
- Drops disposable Taylor banks (tm_sources*.npz, tm_ext*.npz) after in-memory SHA-256 verification.
- Deduplicates all .py files by SHA-256 into distilled/code_cas/<sha256>.py.
- Losslessly compacts basic-weights-*.npz + basic-weights.jsonl per case:
  strips redundant source_pairs (=keys[row_ids]), per-batch exponents (stored once per case),
  and informative-only margin; packs row_ids as uint32, accepted_methods as uint8, and
  bit-exact float64 (wa, wb, gamma) into one zstd-compressed blob per case inside
  distilled/cusp_weights/<family>.sqlite.
- Handles all 20 cross-chunk straddling cases cleanly via _tmp/straddle/.
- Immediately unlinks the .tar.gz archive on success (unless --keep-tar is set).
"""
import argparse, collections, glob, gzip, hashlib, io, json, os, re, shutil, sqlite3, struct, tarfile, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from numpy.lib.format import read_array
import zstandard as zstd

CUSP_PATH_RE = re.compile(
    r"^payload/cusp/(gen30|small|s14|s15|s16|pB10|pB11|pB12|pB13)/(b\d{4})/(.+)$"
)
WEIGHT_NPZ_RE = re.compile(r"^weights/basic-weights-(\d{6})\.npz$")

METHOD_TO_ID = {
    "fast": 0,
    "full": 1,
    "quarter_power_full": 2,
    "quarter_power_bernstein": 3,
    "bernstein": 4,
}


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def iter_manifest(repo: Path, asset: dict):
    mp = repo / asset["manifest"]
    if sha256_file(mp) != asset["manifest_sha256"]:
        raise ValueError(f"Manifest SHA-256 mismatch: {mp}")
    with gzip.open(mp, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def compute_family_case_counts(repo: Path, family: str) -> dict[str, int]:
    """Count total manifest members per case across ALL chunks of a family."""
    counts: dict[str, int] = collections.Counter()
    pat = str(repo / f"manifests/preferred-interval-0.1.0-prelim-{family}-*.tar.gz.files.jsonl.gz")
    mfs = sorted(glob.glob(pat))
    if not mfs:
        raise ValueError(f"No manifests found for family {family}")
    for mf in mfs:
        with gzip.open(mf, "rt", encoding="utf-8") as f:
            for line in f:
                p = json.loads(line)["path"]
                m = CUSP_PATH_RE.match(p)
                if m and m.group(1) == family:
                    counts[m.group(2)] += 1
    return dict(counts)


def open_weights_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path))
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS case_weights (
            case_id TEXT PRIMARY KEY,
            num_batches INTEGER NOT NULL,
            total_rows INTEGER NOT NULL,
            exponents_json TEXT NOT NULL,
            meta_zstd BLOB NOT NULL,
            arrays_zstd BLOB NOT NULL,
            raw_npz_bytes INTEGER NOT NULL,
            raw_jsonl_bytes INTEGER NOT NULL,
            layout_version INTEGER NOT NULL DEFAULT 2
        )
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS run_code (
            case_id TEXT NOT NULL,
            subpath TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            PRIMARY KEY (case_id, subpath)
        )
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS aux_files (
            case_id TEXT NOT NULL,
            subpath TEXT NOT NULL,
            orig_bytes INTEGER NOT NULL,
            orig_sha256 TEXT NOT NULL,
            zstd_blob BLOB NOT NULL,
            PRIMARY KEY (case_id, subpath)
        )
        """
    )
    return con


def open_straddle_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    con.execute("PRAGMA journal_mode=OFF")
    con.execute("PRAGMA synchronous=OFF")
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS batches (
            batch_idx INTEGER PRIMARY KEY,
            n_rows INTEGER NOT NULL,
            row_ids_u32 BLOB NOT NULL,
            wa_f64 BLOB NOT NULL,
            wb_f64 BLOB NOT NULL,
            gamma_f64 BLOB NOT NULL,
            raw_bytes INTEGER NOT NULL
        )
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS kv (
            k TEXT PRIMARY KEY,
            v BLOB NOT NULL
        )
        """
    )
    return con


def parse_weight_npz(batch_idx: int, raw_bytes: bytes) -> tuple:
    """Parse one basic-weights-NNNNNN.npz in memory without np.load overhead."""
    with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
        names = set(zf.namelist())
        expected = {"row_ids.npy", "source_pairs.npy", "wa.npy", "wb.npy", "gamma.npy", "margin.npy", "exponents.npy"}
        if names != expected:
            raise ValueError(f"Unexpected NPZ fields in batch {batch_idx}: {names}")

        def load_arr(name: str) -> np.ndarray:
            with zf.open(name) as fp:
                return read_array(fp, allow_pickle=False)

        row_ids = load_arr("row_ids.npy")
        wa = load_arr("wa.npy")
        wb = load_arr("wb.npy")
        gamma = load_arr("gamma.npy")
        exponents = load_arr("exponents.npy")

    n = len(row_ids)
    if row_ids.dtype != np.int64 or row_ids.shape != (n,):
        raise ValueError(f"Bad row_ids dtype/shape in batch {batch_idx}")
    if n > 0 and (int(row_ids.min()) < 0 or int(row_ids.max()) >= 2**32):
        raise ValueError(f"row_ids out of uint32 range in batch {batch_idx}")
    for nm, arr in (("wa", wa), ("wb", wb), ("gamma", gamma)):
        if arr.dtype != np.float64 or arr.shape != (n,) or not np.all(np.isfinite(arr)):
            raise ValueError(f"Bad {nm} in batch {batch_idx}")

    row_u32 = np.ascontiguousarray(row_ids, dtype="<u4").tobytes()
    wa_b = np.ascontiguousarray(wa, dtype="<f8").tobytes()
    wb_b = np.ascontiguousarray(wb, dtype="<f8").tobytes()
    gm_b = np.ascontiguousarray(gamma, dtype="<f8").tobytes()
    exp_list = exponents.astype(np.int64).tolist()
    return (batch_idx, n, row_u32, wa_b, wb_b, gm_b, len(raw_bytes), exp_list)


def pack_case_weights(
    case_id: str,
    jsonl_bytes: bytes,
    batches_map: dict[int, tuple],
    exponents_list: list,
    cctx: zstd.ZstdCompressor,
) -> tuple:
    """Pack a completed case's basic-weights.jsonl + all batches into two zstd blobs.

    Format of arrays_zstd (uncompressed binary layout):
      For concatenated all N rows in batch order 0..B-1:
        - row_ids:  N * uint32  (<u4)
        - methods:  N * uint8   (METHOD_TO_ID)
        - wa:       N * float64 (<f8)
        - wb:       N * float64 (<f8)
        - gamma:    N * float64 (<f8)
    Format of meta_zstd (UTF-8 JSON):
      list of [rows, cell_path, original_node_index_or_null] for batch 0..B-1.
    """
    lines = jsonl_bytes.decode("utf-8").splitlines()
    num_batches = len(lines)
    if len(batches_map) != num_batches:
        raise ValueError(f"{case_id}: batch count mismatch ({len(batches_map)} vs {num_batches})")

    meta = []
    row_id_chunks = []
    method_chunks = []
    wa_chunks = []
    wb_chunks = []
    gm_chunks = []
    total_rows = 0
    raw_npz_bytes = 0

    for idx, line in enumerate(lines):
        entry = json.loads(line)
        if entry["path"] != f"basic-weights-{idx:06d}.npz":
            raise ValueError(f"{case_id}: non-sequential path {entry['path']} at {idx}")
        if idx not in batches_map:
            raise ValueError(f"{case_id}: missing batch {idx}")
        n, row_u32, wa_b, wb_b, gm_b, rsz = batches_map[idx]
        methods = entry["accepted_methods"]
        if n != entry["rows"] or len(methods) != n:
            raise ValueError(f"{case_id}: row count mismatch at batch {idx}")
        m_bytes = bytes(METHOD_TO_ID[m] for m in methods)
        meta.append([n, entry["cell_path"], entry.get("original_node_index", None)])
        row_id_chunks.append(row_u32)
        method_chunks.append(m_bytes)
        wa_chunks.append(wa_b)
        wb_chunks.append(wb_b)
        gm_chunks.append(gm_b)
        total_rows += n
        raw_npz_bytes += rsz

    # Concatenate columnar arrays with lossless byte-shuffling (layout_version=2)
    def shuffle_bytes(raw_buf: bytes, itemsize: int) -> bytes:
        if total_rows == 0:
            return b""
        return np.frombuffer(raw_buf, dtype=np.uint8).reshape(total_rows, itemsize).T.tobytes()

    raw_arrays = (
        shuffle_bytes(b"".join(row_id_chunks), 4)
        + b"".join(method_chunks)
        + shuffle_bytes(b"".join(wa_chunks), 8)
        + shuffle_bytes(b"".join(wb_chunks), 8)
        + shuffle_bytes(b"".join(gm_chunks), 8)
    )
    expected_len = total_rows * (4 + 1 + 8 + 8 + 8)
    if len(raw_arrays) != expected_len:
        raise ValueError(f"{case_id}: packed array length mismatch")

    meta_zstd = cctx.compress(json.dumps(meta, separators=(",", ":")).encode("utf-8"))
    arrays_zstd = cctx.compress(raw_arrays)
    return (
        case_id,
        num_batches,
        total_rows,
        json.dumps(exponents_list, separators=(",", ":")),
        meta_zstd,
        arrays_zstd,
        raw_npz_bytes,
        len(jsonl_bytes),
        2,
    )


def process_cusp_asset(
    repo: Path,
    tar_path: Path,
    asset: dict,
    distilled: Path,
    straddle_dir: Path,
    zstd_level: int = 9,
    workers: int = 6,
) -> dict:
    family = asset["group"]
    if tar_path.stat().st_size != asset["bytes"]:
        raise ValueError(f"Size mismatch for {tar_path.name}")
    if sha256_file(tar_path) != asset["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {tar_path.name}")

    expected_case_counts = compute_family_case_counts(repo, family)
    weights_db = open_weights_db(distilled / "cusp_weights" / f"{family}.sqlite")
    cas_dir = distilled / "code_cas"
    cas_dir.mkdir(parents=True, exist_ok=True)
    straddle_dir.mkdir(parents=True, exist_ok=True)

    cctx = zstd.ZstdCompressor(level=zstd_level, threads=4)

    # Active in-memory state for cases seen in this archive
    # Load any pre-existing straddle state for this family
    case_seen: dict[str, int] = collections.Counter()
    case_batches: dict[str, dict[int, tuple]] = {}
    case_jsonl: dict[str, bytes] = {}
    case_exponents: dict[str, list] = {}
    straddle_dbs: dict[str, sqlite3.Connection] = {}

    for sp in sorted(straddle_dir.glob(f"{family}_b*.sqlite")):
        cid = sp.stem.split("_", 1)[1]
        scon = open_straddle_db(sp)
        kv = dict(scon.execute("SELECT k, v FROM kv").fetchall())
        case_seen[cid] = int(kv[b"seen"]) if b"seen" in kv else int(kv["seen"])
        if "exponents" in kv:
            case_exponents[cid] = json.loads(kv["exponents"].decode("utf-8"))
        if "jsonl" in kv:
            case_jsonl[cid] = kv["jsonl"]
        bmap = {}
        for bidx, n, r_b, wa_b, wb_b, gm_b, rsz in scon.execute(
            "SELECT batch_idx, n_rows, row_ids_u32, wa_f64, wb_f64, gamma_f64, raw_bytes FROM batches"
        ):
            bmap[bidx] = (n, r_b, wa_b, wb_b, gm_b, rsz)
        case_batches[cid] = bmap
        scon.close()
        sp.unlink()

    run_code_rows = []
    aux_rows = []
    finalized_cases = []

    stats = {
        "asset": asset["name"],
        "group": family,
        "files": 0,
        "payload_bytes": 0,
        "dropped_bank_files": 0,
        "dropped_bank_bytes": 0,
        "npz_batches_parsed": 0,
        "raw_weight_bytes": 0,
        "packed_weight_bytes": 0,
        "cas_py_new": 0,
        "aux_files": 0,
        "cases_finalized": 0,
        "cases_straddling_out": 0,
    }

    def flush_aux():
        if run_code_rows:
            weights_db.executemany(
                "INSERT OR REPLACE INTO run_code (case_id, subpath, sha256) VALUES (?, ?, ?)",
                run_code_rows,
            )
            run_code_rows.clear()
        if aux_rows:
            weights_db.executemany(
                "INSERT OR REPLACE INTO aux_files (case_id, subpath, orig_bytes, orig_sha256, zstd_blob) "
                "VALUES (?, ?, ?, ?, ?)",
                aux_rows,
            )
            aux_rows.clear()
        weights_db.commit()

    def try_finalize(cid: str):
        if case_seen[cid] != expected_case_counts[cid]:
            return
        row = pack_case_weights(
            cid,
            case_jsonl.pop(cid),
            case_batches.pop(cid),
            case_exponents.pop(cid),
            cctx,
        )
        case_seen.pop(cid)
        weights_db.execute(
            """
            INSERT OR REPLACE INTO case_weights
            (case_id, num_batches, total_rows, exponents_json, meta_zstd, arrays_zstd, raw_npz_bytes, raw_jsonl_bytes, layout_version)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            row,
        )
        flush_aux()
        stats["packed_weight_bytes"] += len(row[4]) + len(row[5])
        stats["cases_finalized"] += 1
        finalized_cases.append(cid)

    # Batch NPZ parsing across worker threads for speed on 1.65M tiny ZIP files
    parse_queue: list[tuple[str, int, bytes]] = []

    def drain_parse_queue(pool: ThreadPoolExecutor):
        if not parse_queue:
            return
        results = list(pool.map(lambda item: (item[0], parse_weight_npz(item[1], item[2])), parse_queue))
        parse_queue.clear()
        touched = set()
        for cid, (bidx, n, row_u32, wa_b, wb_b, gm_b, rsz, exp_list) in results:
            if cid not in case_exponents:
                case_exponents[cid] = exp_list
            elif case_exponents[cid] != exp_list:
                raise ValueError(f"{cid}: exponents changed in batch {bidx}")
            case_batches.setdefault(cid, {})[bidx] = (n, row_u32, wa_b, wb_b, gm_b, rsz)
            stats["npz_batches_parsed"] += 1
            stats["raw_weight_bytes"] += rsz
            touched.add(cid)
        for cid in touched:
            if cid in case_seen and case_seen[cid] == expected_case_counts[cid]:
                try_finalize(cid)

    t0 = time.monotonic()
    expected = iter_manifest(repo, asset)

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            with tarfile.open(tar_path, "r|*") as tf:
                for member in tf:
                    tf.members.clear()
                    row = next(expected, None)
                    if row is None or member.name != row["path"] or member.size != row["bytes"] or not member.isfile():
                        raise ValueError(f"Manifest mismatch at {member.name}")
                    stream = tf.extractfile(member)
                    m = CUSP_PATH_RE.match(member.name)
                    if not m or m.group(1) != family:
                        raise ValueError(f"Unexpected path in {family} archive: {member.name}")
                    cid, subpath = m.group(2), m.group(3)
                    base = os.path.basename(subpath)

                    # 1. Disposable Taylor banks: hash in streaming chunks and discard immediately
                    if ("tm_sources" in base or "tm_ext" in base) and base.endswith(".npz"):
                        h = hashlib.sha256()
                        sz = 0
                        while True:
                            chunk = stream.read(2 * 1024 * 1024)
                            if not chunk:
                                break
                            h.update(chunk)
                            sz += len(chunk)
                        if sz != row["bytes"] or h.hexdigest() != row["sha256"]:
                            raise ValueError(f"Bank SHA-256 mismatch for {member.name}")
                        stats["dropped_bank_files"] += 1
                        stats["dropped_bank_bytes"] += sz
                        stats["files"] += 1
                        stats["payload_bytes"] += sz
                        case_seen[cid] += 1
                        if case_seen[cid] == expected_case_counts[cid]:
                            drain_parse_queue(pool)
                            if cid in case_seen:
                                try_finalize(cid)
                        continue

                    data = stream.read()
                    if len(data) != row["bytes"]:
                        raise ValueError(f"Short read for {member.name}")
                    digest = hashlib.sha256(data).hexdigest()
                    if digest != row["sha256"]:
                        raise ValueError(f"Member SHA-256 mismatch for {member.name}")

                    stats["files"] += 1
                    stats["payload_bytes"] += len(data)
                    case_seen[cid] += 1

                    # 2. Weight NPZ batch
                    wm = WEIGHT_NPZ_RE.match(subpath)
                    if wm:
                        parse_queue.append((cid, int(wm.group(1)), data))
                        if len(parse_queue) >= 256:
                            drain_parse_queue(pool)
                        continue

                    # 3. Weight JSONL index
                    if subpath == "weights/basic-weights.jsonl":
                        case_jsonl[cid] = data
                        stats["raw_weight_bytes"] += len(data)
                        if case_seen[cid] == expected_case_counts[cid]:
                            drain_parse_queue(pool)
                            if cid in case_seen:
                                try_finalize(cid)
                        continue

                    # 4. Deduplicated .py code
                    if subpath.endswith(".py"):
                        cas_path = cas_dir / f"{digest}.py"
                        if not cas_path.exists():
                            cas_path.write_bytes(data)
                            stats["cas_py_new"] += 1
                        run_code_rows.append((cid, subpath, digest))
                    else:
                        # 5. Small aux files (box.json, tm_*_s0.json, fresh-bank-mapping.json, fresh-polar/*)
                        aux_rows.append((cid, subpath, len(data), digest, cctx.compress(data)))
                        stats["aux_files"] += 1

                    if case_seen[cid] == expected_case_counts[cid]:
                        drain_parse_queue(pool)
                        if cid in case_seen:
                            try_finalize(cid)

            drain_parse_queue(pool)

        if next(expected, None) is not None or stats["files"] != asset["files"] or stats["payload_bytes"] != asset["payload_bytes"]:
            raise ValueError(f"Census mismatch for {asset['name']}")

        # Finalize any completed cases still open, and spill straddling cases to _tmp/straddle/
        for cid in list(case_seen.keys()):
            if case_seen[cid] == expected_case_counts[cid]:
                try_finalize(cid)
            else:
                spath = straddle_dir / f"{family}_{cid}.sqlite"
                scon = open_straddle_db(spath)
                scon.execute("INSERT INTO kv (k, v) VALUES (?, ?)", ("seen", str(case_seen[cid]).encode("utf-8")))
                if cid in case_exponents:
                    scon.execute(
                        "INSERT INTO kv (k, v) VALUES (?, ?)",
                        ("exponents", json.dumps(case_exponents[cid]).encode("utf-8")),
                    )
                if cid in case_jsonl:
                    scon.execute("INSERT INTO kv (k, v) VALUES (?, ?)", ("jsonl", case_jsonl[cid]))
                bmap = case_batches.get(cid, {})
                scon.executemany(
                    "INSERT INTO batches (batch_idx, n_rows, row_ids_u32, wa_f64, wb_f64, gamma_f64, raw_bytes) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [(bidx, *vals) for bidx, vals in bmap.items()],
                )
                scon.commit()
                scon.close()
                stats["cases_straddling_out"] += 1

        flush_aux()
        weights_db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        weights_db.close()
    except Exception:
        weights_db.close()
        raise

    stats["seconds"] = round(time.monotonic() - t0, 2)
    stats["free_gib"] = round(shutil.disk_usage(distilled).free / 2**30, 2)
    stats["finalized_list_sample"] = finalized_cases[:5]
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("asset_name")
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--tmp-dir", type=Path, required=True)
    ap.add_argument("--distilled", type=Path, required=True)
    ap.add_argument("--zstd-level", type=int, default=9)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--keep-tar", action="store_true")
    args = ap.parse_args()

    release = json.loads((args.repo / "manifests/release-v1.json").read_bytes())
    matches = [a for a in release["assets"] if a["name"] == args.asset_name]
    if len(matches) != 1:
        raise SystemExit(f"Unknown asset: {args.asset_name}")
    asset = matches[0]
    tar_path = args.tmp_dir / asset["name"]
    summary = process_cusp_asset(
        args.repo,
        tar_path,
        asset,
        args.distilled,
        args.tmp_dir / "straddle",
        zstd_level=args.zstd_level,
        workers=args.workers,
    )
    if not args.keep_tar:
        tar_path.unlink()
    ckpt = args.distilled / "checkpoint.jsonl"
    with ckpt.open("a", encoding="utf-8") as f:
        f.write(json.dumps(summary) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
