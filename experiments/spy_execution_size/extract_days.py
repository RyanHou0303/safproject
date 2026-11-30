"""Replay team training and validation days locally; reuse completed caches on restart."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

HERE = Path(__file__).resolve().parent
STREAMS = np.array(["bid_join", "ask_join", "bid_execution", "ask_execution",
                    "bid_cancel", "ask_cancel", "bid_improve", "ask_improve"])


def extract(date, package, output, decoder, executable, inventory):
    dest = output / f"{date}.npz"
    audit_file = output / f"{date}.json"
    raw_rel = f"data/xnas-itch-{date.replace('-', '')}.mbo.dbn.zst"
    source = package / raw_rel
    entry = inventory[raw_rel]
    if source.stat().st_size != int(entry["bytes"]):
        raise ValueError(f"File length mismatch: {source}")
    if dest.exists() and audit_file.exists():
        previous = json.loads(audit_file.read_text())
        if previous["source_sha256"] == entry["sha256"]:
            return previous
    with source.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != entry["sha256"]:
        raise ValueError(f"File checksum mismatch: {source}")
    tz = ZoneInfo("America/New_York")
    start, end = [int(datetime.fromisoformat(f"{date}T{clock}").replace(tzinfo=tz).timestamp()) * 10**9
                  for clock in ("09:45:00", "15:45:00")]
    with tempfile.TemporaryDirectory(prefix="extract_", dir=output) as temporary:
        tmp = Path(temporary)
        with subprocess.Popen([decoder, "-dc", str(source)], stdout=subprocess.PIPE) as reader:
            try:
                subprocess.run([str(executable), str(start), str(end), str(tmp / "events.bin"),
                                str(tmp / "counts.json")], stdin=reader.stdout, check=True)
            finally:
                reader.stdout.close()
            if reader.wait():
                raise ValueError(f"zstd could not decode all of {source}")
        audit = json.loads((tmp / "counts.json").read_text())
        intervals = np.asarray(audit["intervals_ns"], dtype=np.int64)
        rows = np.memmap(tmp / "events.bin", dtype="<i8", mode="r").reshape(-1, 3)
        time, size, dim = rows.T
        if not len(intervals) or np.any(np.diff(time) < 0) or np.any(size <= 0):
            raise ValueError(f"Invalid extracted event stream for {date}")
        # Team Session uses (left, right] at a valid quote boundary.
        pos = np.searchsorted(intervals[:, 0], time, side="left") - 1
        valid = (pos >= 0) & (time <= intervals[np.maximum(pos, 0), 1])
        audit["boundary_excluded_events"] = int((~valid).sum())
        if not np.all(valid):
            time, size, dim = time[valid], size[valid], dim[valid]
        dim = dim.astype(np.int8)
        audit.update(date=date, events=len(time), valid_seconds=float(np.diff(intervals, axis=1).sum()/1e9),
                     counts=np.bincount(dim, minlength=8).tolist(), source_sha256=actual)
        # Uncompressed caches make the second training pass inexpensive.
        np.savez(tmp / "out.npz", time_ns=time, dim=dim, size=size, streams=STREAMS, intervals_ns=intervals)
        (tmp / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        (tmp / "out.npz").replace(dest)
        (tmp / "audit.json").replace(audit_file)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True, help="Extracted SPY MBO package directory")
    parser.add_argument("--split", type=Path, default=HERE.parents[1] / "configs" / "spy_30d.csv")
    parser.add_argument("--output", type=Path, default=HERE / "events")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    with args.split.open() as f:
        dates = [r["trading_date"] for r in csv.DictReader(f) if r["split"] in ("train", "validation")]
    if len(dates) != len(set(dates)):
        raise ValueError("Duplicate date in the split")
    with (args.package / "checksums.csv").open() as f:
        inventory = {r["filename"]: r for r in csv.DictReader(f)}
    decoder = shutil.which("zstd")
    if decoder is None:
        parser.error("Install the zstd command and put it on PATH")
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="spy_hawkes_extract_") as build:
        exe = Path(build) / "extract"
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3",
                        str(HERE / "extract_mbo.cpp"), "-o", str(exe)], check=True)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            jobs = {pool.submit(extract, d, args.package, args.output, decoder, exe, inventory): d for d in dates}
            for job in as_completed(jobs):
                result = job.result()
                print(f"{jobs[job]}: {result['events']:,} events, {result['valid_seconds']:.3f}s", flush=True)


if __name__ == "__main__":
    main()
