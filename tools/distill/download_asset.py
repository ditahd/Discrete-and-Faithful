#!/usr/bin/env python3
"""Disk-safe single-archive downloader for Stage 1 distillation.

Downloads exactly ONE release asset into _tmp/<asset_name> with:
- Hard >= 8 GiB free-disk circuit breaker before download (and >= 6 GiB projected free after)
- HTTP Range resume and strict SHA-256 verification against manifests/release-v1.json
"""
import argparse, hashlib, http.client, json, os, shutil, sys, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path

BASE_URL = "https://github.com/ditahd/Discrete-and-Faithful/releases/download/0.1.0-prelim"
MIN_FREE_BEFORE = 8 * 2**30
MIN_FREE_AFTER = 6 * 2**30


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_disk(dest_dir: Path, need_bytes: int) -> None:
    free = shutil.disk_usage(dest_dir).free
    if free < MIN_FREE_BEFORE:
        raise RuntimeError(
            f"DISK CIRCUIT BREAKER: only {free / 2**30:.2f} GiB free (< 8.00 GiB required)"
        )
    if free - need_bytes < MIN_FREE_AFTER:
        raise RuntimeError(
            f"DISK CIRCUIT BREAKER: downloading {need_bytes / 2**30:.2f} GiB would leave "
            f"{(free - need_bytes) / 2**30:.2f} GiB free (< 6.00 GiB safety floor)"
        )


def download_one(url: str, dest: Path, item: dict, attempts: int = 8) -> None:
    part = dest.with_suffix(dest.suffix + ".part")
    expected_bytes = item["bytes"]
    expected_sha = item["sha256"]

    if dest.exists():
        if dest.stat().st_size == expected_bytes and sha256_file(dest) == expected_sha:
            print(f"[SKIP] {dest.name} already verified ({expected_bytes / 1e9:.3f} GB)", flush=True)
            return
        dest.unlink()

    existing_part = part.stat().st_size if part.exists() else 0
    check_disk(dest.parent, max(0, expected_bytes - existing_part))

    last_err = None
    for attempt in range(1, attempts + 1):
        try:
            if part.exists():
                sz = part.stat().st_size
                if sz == expected_bytes and sha256_file(part) == expected_sha:
                    os.replace(part, dest)
                    print(f"[OK] {dest.name} promoted from .part", flush=True)
                    return
                if sz >= expected_bytes:
                    part.unlink()
            offset = part.stat().st_size if part.exists() else 0
            headers = {"Accept-Encoding": "identity", "User-Agent": "stage1-distiller/1.0"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            req = urllib.request.Request(url, headers=headers)
            t0 = time.monotonic()
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = resp.status
                if offset and status == 206:
                    cr = resp.headers.get("Content-Range", "")
                    if not (cr.startswith(f"bytes {offset}-") and cr.endswith("/" + str(expected_bytes))):
                        part.unlink()
                        raise ValueError(f"Invalid Content-Range: {cr}")
                    mode = "ab"
                else:
                    if status != 200:
                        raise ValueError(f"Unexpected HTTP status {status}")
                    mode = "wb"
                    offset = 0
                with part.open(mode) as out:
                    total = offset
                    last_report = t0
                    while True:
                        chunk = resp.read(2 * 1024 * 1024)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > expected_bytes:
                            raise ValueError("Download exceeded declared size")
                        out.write(chunk)
                        now = time.monotonic()
                        if now - last_report >= 10.0:
                            mb_s = (total - offset) / max(now - t0, 1e-6) / 1e6
                            print(
                                f"  ... {dest.name}: {total / 1e6:.1f}/{expected_bytes / 1e6:.1f} MB ({mb_s:.1f} MB/s)",
                                flush=True,
                            )
                            last_report = now
                    out.flush()
                    os.fsync(out.fileno())
            if part.stat().st_size != expected_bytes:
                raise ValueError(f"Incomplete download: {part.stat().st_size} != {expected_bytes}")
            got_sha = sha256_file(part)
            if got_sha != expected_sha:
                part.unlink()
                raise ValueError(f"SHA-256 mismatch: {got_sha} != {expected_sha}")
            os.replace(part, dest)
            dt = time.monotonic() - t0
            free_gb = shutil.disk_usage(dest.parent).free / 2**30
            print(
                f"[DOWNLOADED] {dest.name} ({expected_bytes / 1e6:.1f} MB in {dt:.1f}s, "
                f"{expected_bytes / max(dt, 1e-6) / 1e6:.1f} MB/s; free={free_gb:.2f} GiB)",
                flush=True,
            )
            return
        except (OSError, ValueError, http.client.HTTPException, urllib.error.URLError) as e:
            last_err = e
            print(f"[RETRY {attempt}/{attempts}] {dest.name}: {e}", flush=True)
            if isinstance(e, urllib.error.HTTPError) and e.code == 416 and part.exists():
                part.unlink()
            time.sleep(min(2 * attempt, 10))
    raise RuntimeError(f"Failed to download {dest.name}: {last_err}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("asset_name", help="Exact release asset filename (e.g. preferred-interval-0.1.0-prelim-inputs-001.tar.gz)")
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--tmp-dir", type=Path, required=True)
    ap.add_argument("--base-url", default=BASE_URL)
    args = ap.parse_args()

    release = json.loads((args.repo / "manifests/release-v1.json").read_bytes())
    matches = [a for a in release["assets"] if a["name"] == args.asset_name]
    if len(matches) != 1:
        raise SystemExit(f"Asset not found in release-v1.json: {args.asset_name}")
    item = matches[0]
    args.tmp_dir.mkdir(parents=True, exist_ok=True)
    url = args.base_url.rstrip("/") + "/" + urllib.parse.quote(item["name"])
    download_one(url, args.tmp_dir / item["name"], item)


if __name__ == "__main__":
    main()
