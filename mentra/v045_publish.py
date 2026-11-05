"""V0.45 publication-only tool. Never imports torch or performs training.

First validate every staged artifact and SHA256; ONLY THEN commit distinct records
sequentially under a single Actions job. Each push is followed by a fresh remote
fetch and exact-byte SHA256 comparison. --dryrun uses a throwaway branch.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARMS = ("A", "B", "C")
SEEDS = tuple(range(4301, 4311))
SHA = re.compile(r"[0-9a-f]{64}\Z")


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def command(*args: str, check=True, binary=False):
    proc = subprocess.run(args, cwd=ROOT, capture_output=True,
                          text=not binary)
    if proc.returncode:
        print("GIT_COMMAND_FAILED", repr(args), "exit", proc.returncode, flush=True)
        print("GIT_STDOUT_FULL", proc.stdout if not binary else repr(proc.stdout), flush=True)
        print("GIT_STDERR_FULL", proc.stderr if not binary else repr(proc.stderr), flush=True)
        if check:
            raise RuntimeError("GIT_COMMAND_FAILED")
    return proc


def git(*args, binary=False):
    return command("git", *args, binary=binary).stdout


def verify_remote(branch: str, path: str, expected: bytes):
    # A NEW network fetch, not the local working-tree object or a cache.
    git("fetch", "--no-tags", "origin", "refs/heads/" + branch)
    fetched = git("rev-parse", "FETCH_HEAD").strip()
    actual = git("show", fetched + ":" + path, binary=True)
    assert digest(actual) == digest(expected), (
        "REMOTE_SHA256_MISMATCH", branch, path, digest(actual), digest(expected))
    assert actual == expected, ("REMOTE_BYTE_MISMATCH", path)
    print("REMOTE_FETCH_SHA256_VERIFIED", path, digest(actual), flush=True)


def push_bounded(branch: str, attempts=5):
    for attempt in range(1, attempts + 1):
        result = command("git", "push", "origin", "HEAD:refs/heads/" + branch,
                         check=False)
        if result.returncode == 0:
            print("PUBLISH_PUSH_OK", branch, attempt, flush=True)
            return
        print("PUBLISH_PUSH_RETRY", attempt, "OF", attempts, flush=True)
        if attempt == attempts:
            raise RuntimeError("BOUNDED_PUSH_RETRIES_EXHAUSTED")
        git("fetch", "--no-tags", "origin", branch)
        git("rebase", "FETCH_HEAD")
        time.sleep(min(2 * attempt, 8))


def commit_bytes(branch: str, path: str, raw: bytes, message: str):
    file = ROOT / path
    if file.exists():
        assert file.read_bytes() == raw, ("EXISTING_FILE_MISMATCH", path)
        verify_remote(branch, path, raw)
        print("ALREADY_PRESENT_IDENTICAL", path, flush=True)
        return
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    git("add", "--", path)
    git("commit", "-m", message)
    push_bounded(branch)
    verify_remote(branch, path, raw)


def load_checked(downloads: Path, mode: str, protocol_sha: str | None):
    expected = [(4301, "INFRA")] if mode == "dryrun" else [
        (seed, arm) for seed in SEEDS for arm in ARMS]
    found = {}
    for seed, arm in expected:
        tag = "v045-infra-smoke" if mode == "dryrun" else "v045-seed%d-%s" % (seed, arm)
        folder = downloads / tag
        manifest = json.loads((folder / "manifest.json").read_bytes())
        assert manifest["seed"] == seed and manifest["arm"] == arm
        assert manifest["filename"] == "result.json"
        raw = (folder / "result.json").read_bytes()
        assert raw.endswith(b"\n") and raw.count(b"\n") == 1
        sha = manifest["sha256"]
        assert SHA.fullmatch(sha) and digest(raw) == sha, (
            "ARTIFACT_SHA256_MISMATCH", seed, arm)
        record = json.loads(raw)
        if mode == "dryrun":
            assert record == {"version": "V0.45-INFRA-SMOKE", "seed": 4301,
                              "arm": "INFRA", "no_training": True}
        else:
            assert manifest["protocol_sha256"] == protocol_sha
            assert record["version"] == "V0.45"
            assert record["seed"] == seed and record["arm"] == arm
            assert record["protocol_sha256"] == protocol_sha
            assert record["weights_saved"] is False
            assert record["cycle3"]["examples"] <= 60000
            assert record["cycle3"]["examples"] % 250 == 0
            assert len(record["cycle3"]["curve"]) == record["cycle3"]["examples"] // 250
            assert set(record["cycle3"]["terminal_case_predictions"]) == {"T2", "T2b"}
            for cell in ("T2", "T2b"):
                entries = record["cycle3"]["terminal_case_predictions"][cell]
                assert len(entries) == (408 if cell == "T2" else 552)
                assert all(isinstance(v["target_byte"], int) and
                           isinstance(v["predicted_byte"], int) for v in entries)
            assert record["environment"]["torch_config"]
            assert record["environment"]["lscpu_model"]
        assert (seed, arm) not in found
        found[(seed, arm)] = (raw, sha)
        print("ARTIFACT_PARSED_SHA_MATCH", seed, arm, sha, flush=True)
    assert len(found) == len(expected) == (1 if mode == "dryrun" else 30)
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("dryrun", "production"), required=True)
    parser.add_argument("--downloads", type=Path, required=True)
    parser.add_argument("--branch", required=True)
    parser.add_argument("--protocol-sha256")
    args = parser.parse_args()
    os.chdir(ROOT)
    assert git("branch", "--show-current").strip() == args.branch
    assert args.branch != "main" if args.mode == "dryrun" else args.branch == "main"
    if args.mode == "production":
        assert args.protocol_sha256 and SHA.fullmatch(args.protocol_sha256)
        protocol = ROOT / "benchmarks/v0.45_confirmatory_protocol.json"
        assert digest(protocol.read_bytes()) == args.protocol_sha256
        assert git("cat-file", "-e", "HEAD:benchmarks/v0.45_confirmatory_protocol.json") == ""
    git("config", "user.name", "mentra-v045-publisher")
    git("config", "user.email", "actions@users.noreply.github.com")
    all_checked = load_checked(args.downloads.resolve(), args.mode, args.protocol_sha256)
    print("COMPLETE_ARTIFACT_SET_VERIFIED", len(all_checked), "NO_SCORES_RELEASED", flush=True)
    for (seed, arm), (raw, sha) in sorted(all_checked.items()):
        path = ("ops/v045_infra_publish_receipt.json" if args.mode == "dryrun"
                else "benchmarks/v0.45_runs/seed%d_%s.json" % (seed, arm))
        commit_bytes(args.branch, path, raw, "V0.45 verified artifact seed%d %s" % (seed, arm))
    print("ALL_REMOTE_RECORDS_SHA_MATCHED", len(all_checked), flush=True)
    if args.mode == "dryrun":
        print("V045_INFRA_PUBLISHER_DRY_RUN_PASSED", flush=True)
    else:
        from .v045_report import make_report
        outputs = make_report(ROOT, all_checked, args.protocol_sha256)
        for path, raw in outputs.items():
            commit_bytes(args.branch, path, raw, "V0.45 final complete confirmatory report")
        print("V045_COMPLETE_FINAL_REPORT_PUBLISHED", flush=True)


if __name__ == "__main__":
    main()
