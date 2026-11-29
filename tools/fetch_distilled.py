#!/usr/bin/env python3
"""Download, verify, and unpack the 0.2.0 distilled release assets."""
import argparse, hashlib, http.client, json, os, shutil, tarfile, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path, PurePosixPath
import zstandard as zstd

DEFAULT_BASE_URL = "https://github.com/ditahd/Discrete-and-Faithful/releases/download/0.2.0"


def sha256_file(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def need(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def safe_dest(root: Path, name: str) -> Path:
    p = PurePosixPath(name)
    need(not p.is_absolute() and ".." not in p.parts and p.parts and p.parts[0] == "distilled", f"Unsafe path: {name}")
    dest = root / str(p)
    need(dest.resolve().is_relative_to(root.resolve()), f"Path escape: {name}")
    return dest


def download(url: str, dest: Path, item: dict, attempts: int = 8) -> None:
    part = dest.with_suffix(dest.suffix + ".part")
    expected_bytes = item["bytes"]
    expected_sha = item["sha256"]
    if dest.exists():
        if dest.stat().st_size == expected_bytes and sha256_file(dest) == expected_sha:
            print(f"[SKIP] {dest.name} already verified", flush=True)
            return
        dest.unlink()

    last_err = None
    for attempt in range(1, attempts + 1):
        try:
            if part.exists():
                sz = part.stat().st_size
                if sz == expected_bytes and sha256_file(part) == expected_sha:
                    os.replace(part, dest)
                    return
                if sz >= expected_bytes:
                    part.unlink()
            offset = part.stat().st_size if part.exists() else 0
            headers = {"Accept-Encoding": "identity"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = resp.status
                if offset and status == 206:
                    cr = resp.headers.get("Content-Range", "")
                    need(cr.startswith(f"bytes {offset}-") and cr.endswith("/" + str(expected_bytes)), "Bad Content-Range")
                    mode = "ab"
                else:
                    need(status == 200, f"Unexpected HTTP status {status}")
                    mode = "wb"
                    offset = 0
                with part.open(mode) as out:
                    total = offset
                    while True:
                        chunk = resp.read(2 * 1024 * 1024)
                        if not chunk:
                            break
                        total += len(chunk)
                        need(total <= expected_bytes, "Download exceeded declared size")
                        out.write(chunk)
                    out.flush()
                    os.fsync(out.fileno())
            need(part.stat().st_size == expected_bytes, "Incomplete download")
            need(sha256_file(part) == expected_sha, f"SHA-256 mismatch for {dest.name}")
            os.replace(part, dest)
            print(f"[DOWNLOADED] {dest.name} ({expected_bytes / 1e6:.1f} MB)", flush=True)
            return
        except (OSError, ValueError, http.client.HTTPException, urllib.error.URLError) as e:
            last_err = e
            if isinstance(e, urllib.error.HTTPError) and e.code == 416 and part.exists():
                part.unlink()
            time.sleep(min(2 * attempt, 8))
    raise RuntimeError(f"Download failed for {dest.name}: {last_err}")


def extract_tar(tar_path: Path, destination: Path, is_zstd: bool) -> int:
    count = 0
    if is_zstd:
        dctx = zstd.ZstdDecompressor()
        with tar_path.open("rb") as raw_in:
            with dctx.stream_reader(raw_in) as zr:
                with tarfile.open(fileobj=zr, mode="r|") as tf:
                    for m in tf:
                        tf.members.clear()
                        need(m.isfile(), f"Non-regular member: {m.name}")
                        dest = safe_dest(destination, m.name)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with dest.open("wb") as out:
                            shutil.copyfileobj(tf.extractfile(m), out, 1024 * 1024)
                        count += 1
    else:
        with tarfile.open(tar_path, mode="r|") as tf:
            for m in tf:
                tf.members.clear()
                need(m.isfile(), f"Non-regular member: {m.name}")
                dest = safe_dest(destination, m.name)
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("wb") as out:
                    shutil.copyfileobj(tf.extractfile(m), out, 1024 * 1024)
                count += 1
    return count


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--assets-dir", type=Path, default=Path("assets-v2"))
    ap.add_argument("--destination", type=Path, default=Path("."))
    ap.add_argument("--group", action="append", help="Optional subset of groups (e.g. base, cusp-meta, weights-pB)")
    ap.add_argument("--keep-assets", action="store_true", help="Keep downloaded assets after unpacking")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parents[1]
    rel = json.loads((repo / "manifests/release-v2.json").read_bytes())
    selected = [a for a in rel["assets"] if not args.group or a["group"] in args.group]
    need(bool(selected), "No matching assets")
    args.assets_dir.mkdir(parents=True, exist_ok=True)
    dest_root = args.destination.resolve()

    split_groups: dict[str, list[tuple[int, dict, Path]]] = {}

    for item in selected:
        p = args.assets_dir / item["name"]
        if not p.exists():
            url = args.base_url.rstrip("/") + "/" + urllib.parse.quote(item["name"])
            need(urllib.parse.urlparse(url).scheme == "https", "HTTPS required")
            download(url, p, item)
        need(p.stat().st_size == item["bytes"] and sha256_file(p) == item["sha256"], f"Asset verification failed: {p.name}")

        kind = item["kind"]
        if kind in ("tar.zst", "tar"):
            n = extract_tar(p, dest_root, is_zstd=(kind == "tar.zst"))
            print(f"[EXTRACTED] {p.name} ({n} files)", flush=True)
            if not args.keep_assets:
                p.unlink()
        elif kind == "file":
            target = safe_dest(dest_root, item["target"])
            target.parent.mkdir(parents=True, exist_ok=True)
            if args.keep_assets:
                shutil.copyfile(p, target)
            else:
                shutil.move(str(p), str(target))
            print(f"[INSTALLED] {item['target']}", flush=True)
        elif kind == "split-part":
            split_groups.setdefault(item["target"], []).append((item["part_index"], item, p))
        else:
            raise ValueError(f"Unknown asset kind: {kind}")

    for target_rel, parts in split_groups.items():
        parts.sort(key=lambda x: x[0])
        part_count = parts[0][1]["part_count"]
        need(len(parts) == part_count, f"Incomplete split parts for {target_rel}")
        target = safe_dest(dest_root, target_rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as out:
            for _, _, pp in parts:
                with pp.open("rb") as inp:
                    shutil.copyfileobj(inp, out, 4 * 1024 * 1024)
        need(
            target.stat().st_size == parts[0][1]["target_bytes"]
            and sha256_file(target) == parts[0][1]["target_sha256"],
            f"Reassembled SHA-256 mismatch for {target_rel}",
        )
        if not args.keep_assets:
            for _, _, pp in parts:
                pp.unlink()
        print(f"[REASSEMBLED] {target_rel} ({target.stat().st_size / 1e9:.3f} GB)", flush=True)

    # Verify SHA256SUMS.distilled when full release was fetched
    if not args.group:
        sums_path = repo / "SHA256SUMS.distilled"
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            expected_sha, relp = line.split("  ", 1)
            fp = dest_root / "distilled" / relp
            need(fp.is_file() and sha256_file(fp) == expected_sha, f"Distilled checksum failure: {relp}")
        print("ALL_DISTILLED_0.2.0_ASSETS_VERIFIED", flush=True)


if __name__ == "__main__":
    main()
