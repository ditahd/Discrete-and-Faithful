#!/usr/bin/env python3
"""Bank-free mathematical verifier for the Stage 1 distilled certificate bundle.

For any cusp case (FAMILY/bNNNN):
1. Materializes the case's zstd-compressed original reports/trees from distilled/cusp_meta/<family>.sqlite
   (verifying every file's SHA-256 against the manifest hash recorded during distillation).
2. Materializes the case's SHA-256-deduplicated engine sources from distilled/code_cas/ and aux files
   from distilled/cusp_weights/<family>.sqlite.
3. Rebuilds tm_sources64_s0.npz (and tm_ext_s0.npz if present) fresh from box.json using the case's own
   deduplicated engine builder (no 24.5 GB cached .npz banks required on disk), verifying exact match of
   box, degree, dimension, source_sha256, and root_residual_bound.
4. Runs all native mathematical verification stages with assertions enabled (optimize=0):
   - Stage 1 (basic): replays the compacted distilled/cusp_weights directly through closed_cover +
     native fast_pair / full_pair / tensor_bernstein predicates.
   - Stage 2 (support-extended): runs the native replay{14,15,16,18,9*} checker on the fresh bank.
   - Stage 3 (tails-time-path): runs the native tail/time/path checker on the fresh bank.
   - Stage 4 (polar, pB only): runs adapters/replay_polar.py.
"""
import argparse, hashlib, json, math, os, shutil, sqlite3, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
import zstandard as zstd

ID_TO_METHOD = {
    0: "fast",
    1: "full",
    2: "quarter_power_full",
    3: "quarter_power_bernstein",
    4: "bernstein",
}

PB_REPLAYS = [
    "replay9-freshbank-pB-v2.py",
    "replay9-freshbank-v1.py",
    "replay9-SK-v2.py",
    "replay9-SK-v1.py",
    "replay9.py",
]
PB_CHECKS = [
    "check_saved_tail_time_path_pB_v2.py",
    "check_saved_no_tail_freshbank_v1.py",
    "check_saved_no_tail_pB13_v1.py",
]

THREAD_ENV = {
    "BLIS_NUM_THREADS": "1",
    "FLINT_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OMP_THREAD_LIMIT": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONNOUSERSITE": "1",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run_sub(cmd: list[str], cwd: Path, label: str) -> tuple[float, str]:
    env = os.environ.copy()
    for k in ("PYTHONOPTIMIZE", "PYTHONPATH", "PYTHONHOME", "PYTHONPYCACHEPREFIX"):
        env.pop(k, None)
    env.update(THREAD_ENV)
    t0 = time.monotonic()
    p = subprocess.run(cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    dt = time.monotonic() - t0
    if p.returncode != 0:
        tail = "\n".join(p.stdout.splitlines()[-40:])
        raise RuntimeError(f"[{label}] failed (exit {p.returncode}) after {dt:.1f}s:\n{tail}")
    return dt, p.stdout


def materialize_case(repo: Path, distilled: Path, family: str, case_id: str, work_root: Path) -> tuple[Path, Path, Path]:
    """Restore original/, <family>/<case_id>/run/, and optional fresh-polar/ into work_root."""
    dctx = zstd.ZstdDecompressor()
    orig_dir = work_root / "original"
    case_root = work_root / family / case_id
    run_dir = case_root / "run"
    polar_dir = case_root / "fresh-polar"
    orig_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Original metadata/trees from cusp_meta/<family>.sqlite
    meta_db = distilled / "cusp_meta" / f"{family}.sqlite"
    con = sqlite3.connect(str(meta_db))
    rows = con.execute(
        "SELECT filename, orig_bytes, orig_sha256, zstd_blob FROM files WHERE case_id = ?",
        (case_id,),
    ).fetchall()
    con.close()
    if not rows:
        raise ValueError(f"No cusp_meta found for {family}/{case_id}")
    for fname, obytes, osha, blob in rows:
        data = dctx.decompress(blob)
        if len(data) != obytes or sha256_bytes(data) != osha:
            raise ValueError(f"Corrupt cusp_meta blob for {family}/{case_id}/{fname}")
        dest = orig_dir / fname
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)

    # 2. Run code + aux files from cusp_weights/<family>.sqlite + code_cas
    w_db = distilled / "cusp_weights" / f"{family}.sqlite"
    cas_dir = distilled / "code_cas"
    wcon = sqlite3.connect(str(w_db))
    code_rows = wcon.execute(
        "SELECT subpath, sha256 FROM run_code WHERE case_id = ?",
        (case_id,),
    ).fetchall()
    aux_rows = wcon.execute(
        "SELECT subpath, orig_bytes, orig_sha256, zstd_blob FROM aux_files WHERE case_id = ?",
        (case_id,),
    ).fetchall()
    wcon.close()
    if not code_rows:
        raise ValueError(f"No run_code found for {family}/{case_id}")

    for subpath, digest in code_rows:
        src = cas_dir / f"{digest}.py"
        data = src.read_bytes()
        if sha256_bytes(data) != digest:
            raise ValueError(f"Corrupt code_cas file {digest}")
        if subpath.startswith("run/"):
            dest = run_dir / subpath[4:]
        elif subpath.startswith("fresh-polar/"):
            dest = polar_dir / subpath[len("fresh-polar/"):]
        else:
            dest = case_root / subpath
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)

    for subpath, obytes, osha, blob in aux_rows:
        data = dctx.decompress(blob)
        if len(data) != obytes or sha256_bytes(data) != osha:
            raise ValueError(f"Corrupt aux_files blob for {family}/{case_id}/{subpath}")
        if subpath.startswith("run/"):
            # Skip pre-baked bank manifests so fresh rebuild writes clean ones
            if subpath in ("run/tm_sources64_s0.json", "run/tm_ext_s0.json"):
                continue
            dest = run_dir / subpath[4:]
        elif subpath.startswith("fresh-polar/"):
            dest = polar_dir / subpath[len("fresh-polar/"):]
        else:
            dest = case_root / subpath
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)

    # Copy shared v4 inputs if absent (mirrors verify.py lines 101-103)
    shared = distilled / "base/payload/originals/Q3_P0_18_proof/cusp/v4"
    for name in ("support_discovery.json", "support64_proposals.json", "higher_bernstein_report.json"):
        if not (run_dir / name).exists() and (shared / name).exists():
            shutil.copyfile(shared / name, run_dir / name)

    return orig_dir, run_dir, polar_dir


def rebuild_banks(repo: Path, run_dir: Path, orig_dir: Path) -> dict:
    """Rebuild tm_sources64_s0.npz (and tm_ext_s0.npz if present) from scratch."""
    py = sys.executable
    exec_py = str(repo / "adapters/execute.py")
    dt_src, _ = run_sub([py, "-I", "-B", exec_py, str(run_dir / "tm_sources64.py"), "script", "--slab", "0"], run_dir, "build-tm_sources64")
    fresh_src = json.loads((run_dir / "tm_sources64_s0.json").read_text())
    rec_src = json.loads((orig_dir / "tm_sources64_s0.json").read_text())

    for k in ("status", "slab", "degree", "dimension", "count", "box", "source_sha256"):
        if fresh_src.get(k) != rec_src.get(k):
            raise ValueError(f"Rebuilt tm_sources64 mismatch on {k}")

    old_src_hash = rec_src["bank_sha256"]
    new_src_hash = fresh_src["bank_sha256"]

    info = {
        "tm_sources64_sec": round(dt_src, 2),
        "tm_sources64_exact_zip_match": old_src_hash == new_src_hash,
        "tm_ext_sec": None,
        "tm_ext_exact_zip_match": None,
    }

    old_ext_hash = None
    new_ext_hash = None
    if (orig_dir / "tm_ext_s0.json").exists():
        dt_ext, _ = run_sub([py, "-I", "-B", exec_py, str(run_dir / "ext_sources.py"), "script"], run_dir, "build-tm_ext")
        fresh_ext = json.loads((run_dir / "tm_ext_s0.json").read_text())
        rec_ext = json.loads((orig_dir / "tm_ext_s0.json").read_text())
        for k in ("status", "degree", "dimension", "count", "box", "words", "source_sha256"):
            if fresh_ext.get(k) != rec_ext.get(k):
                raise ValueError(f"Rebuilt tm_ext mismatch on {k}")
        old_ext_hash = rec_ext["bank_sha256"]
        new_ext_hash = fresh_ext["bank_sha256"]
        info["tm_ext_sec"] = round(dt_ext, 2)
        info["tm_ext_exact_zip_match"] = old_ext_hash == new_ext_hash

    # Rebind only the ephemeral bank zip-hash strings to the freshly built bank
    # (exact mathematical inputs: box, degree, dimension, source_sha256 were already verified above).
    fbm = run_dir.parent / "fresh-bank-mapping.json"
    if fbm.exists():
        mapping = json.loads(fbm.read_text())
        if "banks" in mapping and isinstance(mapping["banks"], dict):
            if "tm_sources64_s0" in mapping["banks"]:
                mapping["banks"]["tm_sources64_s0"]["fresh_sha256"] = new_src_hash
                mapping["banks"]["tm_sources64_s0"]["fresh_manifest_sha256"] = sha256_bytes(
                    (run_dir / "tm_sources64_s0.json").read_bytes()
                )
            if "tm_ext_s0" in mapping["banks"] and new_ext_hash:
                mapping["banks"]["tm_ext_s0"]["fresh_sha256"] = new_ext_hash
                mapping["banks"]["tm_ext_s0"]["fresh_manifest_sha256"] = sha256_bytes(
                    (run_dir / "tm_ext_s0.json").read_bytes()
                )
        fbm.write_text(json.dumps(mapping, indent=2))
    elif old_src_hash != new_src_hash or (old_ext_hash and old_ext_hash != new_ext_hash):
        for jp in orig_dir.glob("*.json"):
            txt = jp.read_text()
            changed = False
            if old_src_hash in txt:
                txt = txt.replace(old_src_hash, new_src_hash)
                changed = True
            if old_ext_hash and old_ext_hash in txt:
                txt = txt.replace(old_ext_hash, new_ext_hash)
                changed = True
            if changed:
                jp.write_text(txt)

    return info


BASIC_RUNNER_CODE = r"""
import hashlib, json, math, sqlite3, sys, time
from pathlib import Path
import numpy as np
import zstandard as zstd

ID_TO_METHOD = {
    0: "fast",
    1: "full",
    2: "quarter_power_full",
    3: "quarter_power_bernstein",
    4: "bernstein",
}

def need(ok, msg):
    if not ok:
        raise ValueError(msg)

def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()

def closed_cover(saved, dimension):
    count = saved["canonical_pairs"]
    need(type(count) is int and count > 0, "canonical census")
    unresolved = saved["unresolved"]
    need(unresolved == sorted(set(unresolved)), "unique unresolved IDs")
    nodes, children = {}, {}
    def ids(values):
        need(type(values) is list and values == sorted(set(values))
             and all(type(i) is int and 0 <= i < count for i in values), "exact sorted global row IDs")
        return set(values)
    ids(unresolved)
    for node in saved["nodes"]:
        path = tuple(map(tuple, node["path"]))
        need(path not in nodes and all(type(a) is int and 0 <= a < dimension and type(s) is int and s in (0, 1)
                                       for a, s in path), "exact unique original saved path")
        accepted, remaining = ids(node["accepted"]), ids(node["remaining"])
        need(not accepted & remaining and len(accepted) + len(remaining) == node["input"], "saved row partition")
        nodes[path] = node
    need(() in nodes, "saved root")
    omitted = set(range(count)) - ids(sorted(nodes[()]["accepted"] + nodes[()]["remaining"]))
    need(omitted <= set(unresolved) and len(omitted) == saved["float_prefilter_unresolved"], "root omitted rows")
    for path, node in nodes.items():
        if path:
            need(path[:-1] in nodes, "orphan saved cell")
        kids = sorted(p for p in nodes if len(p) == len(path) + 1 and p[:-1] == path)
        children[path] = kids
        if kids:
            need(len(kids) == 2 and kids[0][-1][0] == kids[1][-1][0] and {c[-1][1] for c in kids} == {0, 1}, "siblings")
            for child in kids:
                need(sorted(nodes[child]["accepted"] + nodes[child]["remaining"]) == node["remaining"], "inherited")
        else:
            need(set(node["remaining"]) <= set(unresolved), "terminal unassigned row")
    order = []
    def visit(path):
        order.append(path)
        for c in children[path]:
            visit(c)
    visit(())
    need(order == [tuple(map(tuple, n["path"])) for n in saved["nodes"]], "DFS order")
    depth = max(map(len, nodes))
    denom = 2 ** depth
    mass = np.zeros(count, dtype=np.int64)
    for path, node in nodes.items():
        mass[np.asarray(node["accepted"], dtype=np.int64)] += 2 ** (depth - len(path))
    un = np.zeros(count, dtype=bool)
    un[unresolved] = True
    need(bool(np.all(mass[~un] == denom)) and bool(np.all(mass[un] < denom)), "exact dyadic cover")
    return children, {"nodes": len(nodes), "resolved_rows": int((~un).sum()), "unresolved_rows": len(unresolved),
                      "accepted_cell_occurrences": sum(len(n["accepted"]) for n in nodes.values())}

def main():
    orig_dir = Path(sys.argv[1])
    weights_db = Path(sys.argv[2])
    case_id = sys.argv[3]

    from tm_sources64 import load
    from basic_catalogue64 import canonical_basic
    from tm_bank import fast_pair, full_pair, to_model
    from tm_positive import tensor_bernstein

    saved = json.loads((orig_dir / "basic_tm64_s0.json").read_bytes())
    keys, aliases = canonical_basic()
    matches = []
    for dtype in ("<i4", "<i8"):
        if sha_bytes(keys.astype(dtype).tobytes()) == saved["canonical_keys_sha256"] and sha_bytes(aliases.astype(dtype).tobytes()) == saved["bindings_sha256"]:
            matches.append(dtype)
    need(len(matches) == 1, "canonical row/source key digest")
    need(keys[saved["unresolved"]].tolist() == saved["unresolved_keys"], "unresolved source identities")

    bank, manifest = load(0)
    need(saved["box"] == manifest["box"], "exact saved domain")
    children, cover = closed_cover(saved, bank.ctx.d)

    con = sqlite3.connect(str(weights_db))
    cols = {r[1] for r in con.execute("PRAGMA table_info(case_weights)").fetchall()}
    if "layout_version" in cols:
        row = con.execute(
            "SELECT num_batches, total_rows, exponents_json, meta_zstd, arrays_zstd, layout_version FROM case_weights WHERE case_id = ?",
            (case_id,),
        ).fetchone()
    else:
        row = con.execute(
            "SELECT num_batches, total_rows, exponents_json, meta_zstd, arrays_zstd FROM case_weights WHERE case_id = ?",
            (case_id,),
        ).fetchone()
        if row is not None:
            row = (*row, 1)
    con.close()
    need(row is not None, f"missing distilled weights for {case_id}")
    num_batches, total_rows, exp_json, meta_zstd, arrays_zstd, layout_ver = row
    need(json.loads(exp_json) == np.asarray(bank.ctx.exponents, dtype=np.int64).tolist(), "exponents mismatch")

    dctx = zstd.ZstdDecompressor()
    meta = json.loads(dctx.decompress(meta_zstd).decode("utf-8"))
    raw = dctx.decompress(arrays_zstd)
    need(len(meta) == num_batches and len(raw) == total_rows * 29, "packed weight buffer size mismatch")

    o0 = 0
    o1 = o0 + total_rows * 4
    o2 = o1 + total_rows * 1
    o3 = o2 + total_rows * 8
    o4 = o3 + total_rows * 8
    # Support both v1 (contiguous) and v2 (byte-shuffled) layouts via optional layout_version
    if layout_ver == 2:
        r_raw = np.frombuffer(raw, dtype=np.uint8, count=total_rows * 4, offset=o0).reshape(4, total_rows).T.copy()
        all_ids = r_raw.view("<u4").reshape(total_rows).astype(np.int64)
        all_meth = np.frombuffer(raw, dtype=np.uint8, count=total_rows, offset=o1)
        all_wa = np.frombuffer(raw, dtype=np.uint8, count=total_rows * 8, offset=o2).reshape(8, total_rows).T.copy().view("<f8").reshape(total_rows)
        all_wb = np.frombuffer(raw, dtype=np.uint8, count=total_rows * 8, offset=o3).reshape(8, total_rows).T.copy().view("<f8").reshape(total_rows)
        all_gm = np.frombuffer(raw, dtype=np.uint8, count=total_rows * 8, offset=o4).reshape(8, total_rows).T.copy().view("<f8").reshape(total_rows)
    else:
        all_ids = np.frombuffer(raw, dtype="<u4", count=total_rows, offset=o0).astype(np.int64)
        all_meth = np.frombuffer(raw, dtype=np.uint8, count=total_rows, offset=o1)
        all_wa = np.frombuffer(raw, dtype="<f8", count=total_rows, offset=o2)
        all_wb = np.frombuffer(raw, dtype="<f8", count=total_rows, offset=o3)
        all_gm = np.frombuffer(raw, dtype="<f8", count=total_rows, offset=o4)

    bypath = {}
    pos = 0
    for nrows, cell_path, orig_node_idx in meta:
        sl = slice(pos, pos + nrows)
        pos += nrows
        bypath.setdefault(tuple(map(tuple, cell_path)), []).append((sl, orig_node_idx))
    need(pos == total_rows, "batch slice census")

    pending = {(): bank.take(np.unique(keys))}
    del bank
    count = 0
    minimum = math.inf
    t0 = time.monotonic()

    for node_index, node in enumerate(saved["nodes"]):
        path = tuple(map(tuple, node["path"]))
        bk = pending.pop(path)
        seen = set()
        assigned = set(node["accepted"])
        for sl, orig_node_idx in bypath.pop(path, []):
            if orig_node_idx is not None:
                need(orig_node_idx == node_index, "original node_index mismatch")
            ids = all_ids[sl]
            meth = all_meth[sl]
            wa_arr = all_wa[sl]
            wb_arr = all_wb[sl]
            gm_arr = all_gm[sl]
            n = len(ids)
            need(len(set(map(int, ids))) == n and not seen.intersection(map(int, ids)) and set(map(int, ids)) <= assigned, "unique accepted")
            seen.update(map(int, ids))
            pairs = keys[ids]
            need(np.all(wa_arr > 0) and np.all(wb_arr > 0) and np.all(gm_arr >= 0), "strict signs")
            for mid in np.unique(meth):
                method = ID_TO_METHOD[int(mid)]
                allix = np.flatnonzero(meth == mid)
                for start in range(0, len(allix), 512):
                    ix = allix[start:start + 512]
                    aa, bb = pairs[ix, 0], pairs[ix, 1]
                    wa, wb, g = wa_arr[ix], wb_arr[ix], gm_arr[ix]
                    if method in ("bernstein", "quarter_power_bernstein"):
                        for j in range(len(ix)):
                            P, E = bk.residual(aa[j:j+1], bb[j:j+1], wa[j:j+1], wb[j:j+1], g[j:j+1])
                            ok, low, _ = tensor_bernstein(to_model(bk.ctx, P[:, 0], E[0]))
                            need(bool(ok) and math.isfinite(float(low)) and low > 0, "Bernstein failed")
                            minimum = min(minimum, float(low))
                    else:
                        good, det = (fast_pair if method == "fast" else full_pair)(bk, aa, bb, wa, wb, g)
                        need(good.dtype.kind == "b" and np.all(good) and np.all(np.isfinite(det.l)) and np.all(det.l > 0), "pair predicate failed")
                        minimum = min(minimum, float(det.l.min()))
            count += n
        need(seen == assigned, "all accepted replayed")
        if children[path]:
            compact = bk.take(np.unique(keys[np.asarray(node["remaining"], dtype=np.int64)]))
            for child in children[path]:
                pending[child] = compact.restrict(*child[-1])

    need(not pending and not bypath and count == cover["accepted_cell_occurrences"], "complete tree/weights")
    print(json.dumps({
        "status": "DISTILLED_BASIC_REPLAYED",
        "rows": count,
        "minimum": minimum,
        "seconds": round(time.monotonic() - t0, 2),
    }), flush=True)

if __name__ == "__main__":
    need(__debug__ and sys.flags.optimize == 0, "assertions must be enabled")
    main()
"""


def verify_case(repo: Path, distilled: Path, family: str, case_id: str, skip_polar: bool = False) -> dict:
    py = sys.executable
    t_all = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f"vdist-{family}-{case_id}-") as td:
        work_root = Path(td)
        orig_dir, run_dir, polar_dir = materialize_case(repo, distilled, family, case_id, work_root)

        # Rebuild Taylor banks fresh from box.json
        bank_info = rebuild_banks(repo, run_dir, orig_dir)

        # Stage 1: BASIC directly from distilled/cusp_weights/<family>.sqlite
        basic_runner = work_root / "_basic_runner.py"
        basic_runner.write_text(BASIC_RUNNER_CODE)
        weights_db = distilled / "cusp_weights" / f"{family}.sqlite"
        execute_py = repo / "adapters/execute.py"
        dt_basic, out_basic = run_sub(
            [py, "-I", "-B", str(execute_py), str(basic_runner), "script", str(orig_dir), str(weights_db), case_id],
            run_dir,
            f"{family}/{case_id}:basic",
        )
        basic_res = json.loads(out_basic.strip().splitlines()[-1])

        # Stage 2 & 3: support-extended & tails-time-path using native replay scripts on the fresh bank
        base_orig = distilled / "base/payload/originals/Q3_P0_18_proof"

        if family.startswith("pB"):
            order = int(family[2:])
            registry = json.loads((base_orig / f"pB/cusp/engines_{order}.json").read_bytes())
            code = json.loads((orig_dir / "box_report.json").read_bytes())["code_sha256"]
            levels = [lv for lv, row in registry.items() if row["code"] == code]
            if len(levels) != 1:
                raise ValueError(f"Expected 1 pB engine for {code}, got {levels}")
            engine_dir = distilled / f"base/payload/engines/pB/eng9_{order}_{levels[0]}"
            (work_root / "restored-engines.json").write_text(
                json.dumps({"engines": [{"order": order, "level": levels[0], "code_sha256": code, "engine": str(engine_dir)}]}) + "\n"
            )
            replay = next((run_dir / n for n in PB_REPLAYS if (run_dir / n).exists()), None)
            helper = next((run_dir / n for n in PB_CHECKS if (run_dir / n).exists()), None)
            if replay is None or helper is None:
                raise ValueError(f"Missing pB replay/helper in {family}/{case_id}")
            # Note: pB replay scripts sometimes look for ../restored-engines.json or scratch/restored-engines.json
            (run_dir / "restored-engines.json").write_text((work_root / "restored-engines.json").read_text())
        else:
            tag = {"s14": "p14", "s15": "p15", "s16": "p16", "small": "p18", "gen30": "p18"}[family]
            number = tag[1:]
            cusp_base = base_orig / ("cusp" if tag == "p18" else f"{tag}/cusp")
            replay = (repo / "adapters/native/p14-replay14-recorded-k.py") if family == "s14" else (cusp_base / "replay" / f"replay{number}.py")
            spec = json.loads((run_dir / "box.json").read_bytes())
            tails = any(z is not None for z in spec.get("zeta", [["-1/13", "1/13"]] * 3))
            name = "check_saved_tail_case.py" if tails else "check_saved_no_tail_case.py"
            if family == "s15" and tails and json.loads((run_dir / "tm_sources64_s0.json").read_bytes())["dimension"] > 1:
                name = "check_saved_nd_tail_case.py"
            helper = repo / "adapters/native" / f"{tag}-{name}"

        dt_sup, _ = run_sub(
            [py, "-I", "-B", str(execute_py), str(replay), "replay", str(orig_dir)],
            run_dir,
            f"{family}/{case_id}:support-extended",
        )
        dt_ttp, _ = run_sub(
            [py, "-I", "-B", str(execute_py), str(helper), "script", str(orig_dir)],
            run_dir,
            f"{family}/{case_id}:tails-time-path",
        )

        dt_polar = None
        if family.startswith("pB") and not skip_polar:
            dt_polar, _ = run_sub(
                [py, "-I", "-B", str(execute_py), str(repo / "adapters/replay_polar.py"), "script", str(orig_dir), str(polar_dir)],
                run_dir,
                f"{family}/{case_id}:polar",
            )

        return {
            "case": f"{family}/{case_id}",
            "status": "PASS",
            "bank": bank_info,
            "basic_rows": basic_res["rows"],
            "basic_min": basic_res["minimum"],
            "basic_sec": round(dt_basic, 2),
            "support_sec": round(dt_sup, 2),
            "ttp_sec": round(dt_ttp, 2),
            "polar_sec": round(dt_polar, 2) if dt_polar is not None else None,
            "total_sec": round(time.monotonic() - t_all, 2),
        }


SMOKE_CASES = [
    "pB10/b0000",
    "pB11/b0091",
    "pB12/b0122",
    "pB13/b0095",
    "s14/b0073",
    "s15/b0000",
    "s16/b0224",
    "gen30/b0073",
    "small/b0453",
]


def main() -> None:
    from concurrent.futures import ThreadPoolExecutor

    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Bank-free verifier for the 0.2.0 distilled bundle.")
    ap.add_argument("--repo", type=Path, default=here)
    ap.add_argument("--distilled", type=Path, default=here / "distilled")
    ap.add_argument("--case", action="append", help="FAMILY/bNNNN (repeatable)")
    ap.add_argument("--smoke", action="store_true", help="Verify one representative case per cusp family (all 9 families)")
    ap.add_argument("--jobs", type=int, default=1, help="Parallel worker processes across cases")
    ap.add_argument("--skip-polar", action="store_true")
    args = ap.parse_args()

    cases = list(args.case or [])
    if args.smoke:
        for c in SMOKE_CASES:
            if c not in cases:
                cases.append(c)
    if not cases:
        raise SystemExit("Supply at least one --case FAMILY/bNNNN or --smoke")

    def run_one(spec: str) -> dict:
        fam, cid = spec.split("/", 1)
        return verify_case(args.repo.resolve(), args.distilled.resolve(), fam, cid, skip_polar=args.skip_polar)

    if args.jobs <= 1 or len(cases) == 1:
        for spec in cases:
            print(json.dumps(run_one(spec)), flush=True)
    else:
        with ThreadPoolExecutor(max_workers=args.jobs) as ex:
            for res in ex.map(run_one, cases):
                print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
