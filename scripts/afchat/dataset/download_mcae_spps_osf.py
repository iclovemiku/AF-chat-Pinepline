"""
Recursively download MCAE-SPPS from OSF (node 9jyzc) with resume and retries.

  python scripts/afchat/dataset/download_mcae_spps_osf.py

Public project: https://osf.io/9jyzc/ (DOI 10.17605/OSF.IO/9JYZC)

Skips files that already exist with the same size as reported by OSF.
Writes to *.part then renames on success to survive timeouts mid-stream.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import requests
from requests.exceptions import ChunkedEncodingError, ConnectionError, ReadTimeout, Timeout


def _fmt_bytes(n: float) -> str:
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f}{u}"
        n /= 1024
    return f"{n:.1f}PB"


def parse_args():
    repo_root = Path(__file__).resolve().parents[3]
    p = argparse.ArgumentParser(description="Download MCAE-SPPS from OSF (9jyzc).")
    p.add_argument(
        "--output-root",
        default=str(repo_root / "data" / "afchat" / "raw_sources" / "mcae_spps"),
        help="Destination directory (mirrors OSF folder layout under it).",
    )
    p.add_argument(
        "--connect-timeout",
        type=float,
        default=30.0,
        help="Seconds to wait for TCP connect.",
    )
    p.add_argument(
        "--read-timeout",
        type=float,
        default=600.0,
        help="Seconds to wait between reads while streaming a file.",
    )
    p.add_argument(
        "--max-retries",
        type=int,
        default=8,
        help="Per-file download attempts before failing.",
    )
    p.add_argument(
        "--retry-base-delay",
        type=float,
        default=2.0,
        help="Base delay (seconds) before retry; exponential backoff + jitter.",
    )
    p.add_argument(
        "--api-max-retries",
        type=int,
        default=12,
        help="Retries for OSF JSON listing (GET api.osf.io), e.g. 502/503/504.",
    )
    return p.parse_args()


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "AF-chat-Pipeline OSF downloader"})
    return s


def _get_listing(
    session: requests.Session,
    url: str,
    *,
    api_max_retries: int,
    retry_base_delay: float,
) -> requests.Response:
    """GET api.osf.io listing page; retry on transient HTTP and network errors."""
    api_max_retries = max(1, api_max_retries)
    transient = (ReadTimeout, Timeout, ConnectionError, ChunkedEncodingError)
    for attempt in range(1, api_max_retries + 1):
        try:
            r = session.get(url, timeout=120)
            if r.status_code in (429, 502, 503, 504):
                if attempt >= api_max_retries:
                    r.raise_for_status()
                delay = retry_base_delay * (2 ** (attempt - 1)) + random.uniform(
                    0, min(8.0, retry_base_delay * 2)
                )
                print(
                    f"[api retry {attempt}/{api_max_retries}] HTTP {r.status_code}; "
                    f"sleep {delay:.1f}s",
                    flush=True,
                )
                time.sleep(delay)
                continue
            r.raise_for_status()
            return r
        except transient as e:
            if attempt >= api_max_retries:
                raise
            delay = retry_base_delay * (2 ** (attempt - 1)) + random.uniform(0, 3.0)
            print(
                f"[api retry {attempt}/{api_max_retries}] {e!r}; sleep {delay:.1f}s",
                flush=True,
            )
            time.sleep(delay)
    raise RuntimeError("OSF listing GET failed without raising")


def _download_one(
    session: requests.Session,
    url: str,
    dest: Path,
    expected_size: int,
    *,
    connect_timeout: float,
    read_timeout: float,
    max_retries: int,
    retry_base_delay: float,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    timeout = (connect_timeout, read_timeout)
    transient = (ReadTimeout, Timeout, ConnectionError, ChunkedEncodingError)

    last_err: BaseException | None = None
    for attempt in range(1, max_retries + 1):
        part.unlink(missing_ok=True)
        try:
            with session.get(url, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                with open(part, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            got = part.stat().st_size if part.exists() else 0
            if expected_size > 0 and got != expected_size:
                part.unlink(missing_ok=True)
                raise OSError(f"size mismatch: got {got} expected {expected_size}")
            part.replace(dest)
            return
        except transient as e:
            last_err = e
            part.unlink(missing_ok=True)
            if attempt >= max_retries:
                break
            delay = retry_base_delay * (2 ** (attempt - 1))
            delay += random.uniform(0, min(5.0, delay * 0.2))
            print(
                f"[retry {attempt}/{max_retries}] {dest}: {e!r}; sleep {delay:.1f}s",
                flush=True,
            )
            time.sleep(delay)
        except Exception:
            part.unlink(missing_ok=True)
            raise

    assert last_err is not None
    raise last_err


def main() -> None:
    args = parse_args()
    dest_root = Path(args.output_root)
    dest_root.mkdir(parents=True, exist_ok=True)

    root_api = "https://api.osf.io/v2/nodes/9jyzc/files/osfstorage/"
    session = _session()
    stats = {"files": 0, "downloaded": 0, "skipped": 0, "bytes": 0}

    def process_folder(api_url: str, rel: Path) -> None:
        while api_url:
            r = _get_listing(
                session,
                api_url,
                api_max_retries=args.api_max_retries,
                retry_base_delay=args.retry_base_delay,
            )
            j = r.json()
            for it in j["data"]:
                attr = it["attributes"]
                kind = attr.get("kind")
                name = attr.get("name")
                if kind == "folder":
                    child_url = it["relationships"]["files"]["links"]["related"]["href"]
                    process_folder(child_url, rel / name)
                elif kind == "file":
                    stats["files"] += 1
                    size = int(attr.get("size") or 0)
                    local = dest_root / rel / name
                    if local.exists() and local.stat().st_size == size and size > 0:
                        stats["skipped"] += 1
                        print(f"[skip] {local} ({_fmt_bytes(size)})", flush=True)
                        continue
                    dl = it["links"]["download"]
                    _download_one(
                        session,
                        dl,
                        local,
                        size,
                        connect_timeout=args.connect_timeout,
                        read_timeout=args.read_timeout,
                        max_retries=args.max_retries,
                        retry_base_delay=args.retry_base_delay,
                    )
                    got = local.stat().st_size if local.exists() else 0
                    stats["downloaded"] += 1
                    stats["bytes"] += got
                    print(f"[ok] {local} ({_fmt_bytes(got)})", flush=True)
            api_url = j["links"].get("next")

    process_folder(root_api, Path("."))
    print(
        "DONE",
        stats,
        "downloaded_size",
        _fmt_bytes(float(stats["bytes"])),
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        sys.exit(130)
