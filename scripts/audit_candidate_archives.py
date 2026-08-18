#!/usr/bin/env python3
"""Recompute integrity for archived DREAMPlace candidate pools.

The archive manifest is written only after every Zstandard frame has passed
``zstd -t``.  This auditor independently recomputes the size and SHA-256 of
every surviving archive and verifies the exact contiguous cfg_000..cfg_999
file set.  Optional frame validation can be enabled for a full decompression
test in addition to the cryptographic identity check.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import re
import subprocess
import tempfile


ARCHIVE_NAME = re.compile(r"cfg_(\d+)_final\.def\.zst")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_file(item):
    root, name, expected, validate_frames = item
    path = os.path.join(root, name)
    result = {
        "archive_file": name,
        "exists": os.path.isfile(path),
    }
    if not result["exists"]:
        result.update({
            "actual_bytes": None,
            "actual_sha256": None,
            "size_matches": False,
            "sha256_matches": False,
            "frame_valid": False if validate_frames else None,
            "passed": False,
        })
        return result
    actual_bytes = os.path.getsize(path)
    actual_sha256 = sha256(path)
    frame_valid = None
    if validate_frames:
        completed = subprocess.run(
            ["zstd", "-q", "-t", "--", path],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=False,
        )
        frame_valid = completed.returncode == 0
    result.update({
        "actual_bytes": actual_bytes,
        "actual_sha256": actual_sha256,
        "size_matches": actual_bytes == expected.get("compressed_bytes"),
        "sha256_matches": (
            actual_sha256 == expected.get("compressed_sha256")),
        "frame_valid": frame_valid,
    })
    result["passed"] = (
        result["size_matches"]
        and result["sha256_matches"]
        and (frame_valid is not False)
    )
    return result


def audit_circuit(root, circuit, jobs, validate_frames):
    circuit_root = os.path.join(root, circuit)
    manifest_path = os.path.join(
        circuit_root, "candidate_archive_manifest.json")
    errors = []
    try:
        with open(manifest_path, encoding="utf-8") as stream:
            manifest = json.load(stream)
    except Exception as exc:
        return {
            "circuit": circuit,
            "manifest": manifest_path,
            "errors": [f"{type(exc).__name__}: {exc}"],
            "passed": False,
        }

    records = manifest.get("records", [])
    records_by_name = {
        row.get("archive_file"): row
        for row in records
        if isinstance(row, dict)
        and isinstance(row.get("archive_file"), str)
    }
    actual_names = sorted(
        name for name in os.listdir(circuit_root)
        if ARCHIVE_NAME.fullmatch(name)
    )
    expected_names = [
        f"cfg_{index:03d}_final.def.zst" for index in range(1000)
    ]
    if actual_names != expected_names:
        errors.append("archive file set is not exactly cfg_000..cfg_999")
    if set(records_by_name) != set(expected_names):
        errors.append("manifest record set is not exactly cfg_000..cfg_999")
    if len(records) != len(records_by_name):
        errors.append("manifest contains duplicate or malformed records")

    items = [
        (circuit_root, name, records_by_name.get(name, {}), validate_frames)
        for name in expected_names
    ]
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        files = list(executor.map(audit_file, items))
    mismatches = [row for row in files if not row["passed"]]
    total_bytes = sum(
        row["actual_bytes"] or 0 for row in files if row["exists"])
    manifest_checks = {
        "passed_true": manifest.get("passed") is True,
        "expected_count_1000": manifest.get("expected_count") == 1000,
        "archive_count_1000": manifest.get("archive_count") == 1000,
        "remaining_raw_count_zero": (
            manifest.get("remaining_raw_count") == 0),
        "record_count_1000": len(records) == 1000,
        "compressed_byte_total_matches": (
            manifest.get("compressed_bytes") == total_bytes),
    }
    passed = (
        not errors
        and not mismatches
        and all(manifest_checks.values())
    )
    return {
        "circuit": circuit,
        "manifest": manifest_path,
        "archive_count": len(actual_names),
        "verified_file_count": len(files) - len(mismatches),
        "verified_bytes": total_bytes,
        "validate_frames": validate_frames,
        "manifest_checks": manifest_checks,
        "errors": errors,
        "mismatches": mismatches,
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--circuits", nargs="+", required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--validate_frames", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")

    root = os.path.abspath(os.path.expanduser(args.root))
    circuits = [
        audit_circuit(root, circuit, args.jobs, args.validate_frames)
        for circuit in args.circuits
    ]
    report = {
        "root": root,
        "circuits": circuits,
        "archive_count": sum(
            row.get("archive_count", 0) for row in circuits),
        "verified_file_count": sum(
            row.get("verified_file_count", 0) for row in circuits),
        "verified_bytes": sum(
            row.get("verified_bytes", 0) for row in circuits),
        "passed": all(row["passed"] for row in circuits),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=os.path.dirname(os.path.abspath(args.output)),
        prefix=os.path.basename(args.output) + ".",
        suffix=".tmp",
        delete=False,
    ) as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        temporary = stream.name
    os.replace(temporary, args.output)
    print(json.dumps({
        "archive_count": report["archive_count"],
        "verified_file_count": report["verified_file_count"],
        "verified_bytes": report["verified_bytes"],
        "circuits": {
            row["circuit"]: row["passed"] for row in circuits
        },
        "passed": report["passed"],
    }, indent=2, sort_keys=True))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
