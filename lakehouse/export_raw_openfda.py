"""
Download raw MAUDE reports from openFDA, unchanged, for the Databricks bronze table.

Unlike ingestion/fetch_maude_events.py, which flattens each report as it downloads, this keeps every
field of every report: bronze is meant to hold the source as it arrived. To spread the sample over a
year rather than its first week, the target is split evenly across the twelve months.

Writes two files:
  data/raw/openfda/maude_raw_<year>_<n>.jsonl.gz            one raw report per line (gzip)
  data/raw/openfda/maude_raw_<year>_<n>.reference.json      the pandas pipeline's counts for that file,
                                                            which the silver notebook reconciles against

Usage (from the repository root; OPENFDA_API_KEY in .env raises openFDA's daily limit):
  python lakehouse/export_raw_openfda.py --year 2024 --target 50000
"""

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(REPO_ROOT / ".env")
except ImportError:
    pass

from ingestion.fetch_maude_events import BASE_URL, PAGE_LIMIT, extract_next_url, sanitize_api_key  # noqa: E402
from lakehouse.reference import ReferenceCounter  # noqa: E402

MAX_RETRIES = 5


def month_windows(year: int) -> list[tuple[str, str]]:
    windows = []
    for month in range(1, 13):
        start = date(year, month, 1)
        end = (date(year + (month == 12), month % 12 + 1, 1)) - timedelta(days=1)
        windows.append((start.strftime("%Y%m%d"), end.strftime("%Y%m%d")))
    return windows


def get_with_retries(url: str, params: dict | None) -> requests.Response | None:
    for attempt in range(MAX_RETRIES):
        try:
            response = requests.get(url, params=params, timeout=60)
        except requests.RequestException as err:
            print(f"    network error ({err}); retrying")
            time.sleep(2 ** attempt)
            continue
        if response.status_code == 429:
            print("    rate limited by openFDA; waiting 30 s")
            time.sleep(30)
            continue
        if response.status_code == 404:  # openFDA's answer when nothing (more) matches
            return None
        if response.status_code >= 500:
            time.sleep(2 ** attempt)
            continue
        response.raise_for_status()
        return response
    raise RuntimeError(f"openFDA did not answer after {MAX_RETRIES} attempts")


def fetch_window(start: str, end: str, want: int, api_key: str | None, out, counter: ReferenceCounter) -> int:
    """Stream up to `want` raw reports received between start and end (inclusive) into `out`."""
    params = {
        "search": f"_exists_:mdr_text AND date_received:[{start} TO {end}]",
        "limit": min(PAGE_LIMIT, want),
        "sort": "date_received:asc",
    }
    if api_key:
        params["api_key"] = api_key
    url, written = BASE_URL, 0
    while url and written < want:
        response = get_with_retries(url, params if url == BASE_URL else None)
        if response is None:
            break
        results = response.json().get("results", [])
        if not results:
            break
        for record in results[: want - written]:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            counter.add(record)
            written += 1
        url = extract_next_url(response.headers.get("Link"))
        if url and api_key and "api_key=" not in url:
            url += ("&" if "?" in url else "?") + f"api_key={api_key}"
        time.sleep(0.25)
    return written


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--target", type=int, default=50_000, help="Total reports, split evenly over 12 months")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "raw" / "openfda")
    args = parser.parse_args()

    api_key = sanitize_api_key(os.getenv("OPENFDA_API_KEY"))
    if not api_key:
        print("[NOTE] No OPENFDA_API_KEY: openFDA allows 1,000 requests a day without one; this run needs about "
              f"{args.target // PAGE_LIMIT + 12}.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"maude_raw_{args.year}_{args.target}"
    data_path = args.out_dir / f"{stem}.jsonl.gz"
    ref_path = args.out_dir / f"{stem}.reference.json"

    per_month = -(-args.target // 12)
    counter, total = ReferenceCounter(), 0
    with gzip.open(data_path, "wt", encoding="utf-8") as out:
        for start, end in month_windows(args.year):
            want = min(per_month, args.target - total)
            if want <= 0:
                break
            got = fetch_window(start, end, want, api_key, out, counter)
            total += got
            print(f"  {start[:6]}: {got:,} reports (total {total:,})")

    reference = {
        "source": "openFDA device/event, raw records, unchanged",
        "search": f"_exists_:mdr_text AND date_received in {args.year}, up to {per_month} per month",
        "file": data_path.name,
        "sha256": sha256(data_path),
        **counter.result(),
    }
    ref_path.write_text(json.dumps(reference, indent=2), encoding="utf-8")
    size_mb = data_path.stat().st_size / 1e6
    print(f"\nWrote {total:,} raw reports to {data_path} ({size_mb:.1f} MB)")
    print(f"Reference counts in {ref_path}:")
    print(json.dumps({k: v for k, v in reference.items() if k not in ("source", "search", "file", "sha256")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
