"""Private, reproducible development challenges; no training rows or model calls."""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import secrets
import unicodedata
from pathlib import Path

from ..tokenization.bpe import digest

SCHEMA = "mentra-reasoning-challenge-v1"
DOMAINS = ("arithmetic", "ordering", "rule_chain")
ROLES = ("base", "changed", "irrelevant", "transfer", "missing", "verify_correct", "verify_wrong")
PAIR_KEYS = ("premise_change", "irrelevant_invariance", "compositional_transfer",
             "missing_information", "verification", "all_roles")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def hash_valid(value) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def file_hash(path) -> str:
    with Path(path).open("rb") as handle:
        h = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def write_private(path, payload) -> str:
    """Exclusive receipt: do not overwrite a prior challenge or observed output."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
        handle.write(raw)
    return hashlib.sha256(raw).hexdigest()


def read_pinned(path, expected_sha256):
    _require(hash_valid(expected_sha256), "an exact file SHA-256 is required")
    raw = Path(path).read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == expected_sha256, "pinned file hash mismatch")
    return json.loads(raw)


def oracle(domain, facts) -> str:
    """Solve supplied facts independently of model text and proposed verdict."""
    if domain == "arithmetic":
        if any(facts[k] is None for k in ("groups", "each", "removed")):
            return "unknown"
        return str(sum(facts["each"] for _ in range(facts["groups"])) - facts["removed"])
    if domain == "ordering":
        graph = {}
        for higher, lower in facts["edges"]:
            graph.setdefault(higher, set()).add(lower)

        def reaches(start, target):
            pending, seen = list(graph.get(start, ())), {start}
            while pending:
                node = pending.pop()
                if node == target:
                    return True
                if node not in seen:
                    seen.add(node)
                    pending.extend(graph.get(node, ()))
            return False

        a, b = facts["query"]
        forward, reverse = reaches(a, b), reaches(b, a)
        return "yes" if forward and not reverse else "no" if reverse and not forward else "unknown"
    if domain == "rule_chain":
        rules = dict(facts["rules"])
        current = facts["start"]
        for _ in range(facts["steps"]):
            if current not in rules:
                return "unknown"
            current = rules[current]
        return current
    raise ValueError("unknown challenge domain")


def render_task(domain, facts) -> str:
    if domain == "arithmetic":
        groups, each, removed = (facts[k] for k in ("groups", "each", "removed"))
        removed_text = f" Then {removed} are removed." if removed is not None else " An unspecified number is removed."
        return (f"There are {groups} {facts['container']}, each holding {each} counters."
                f"{removed_text} How many counters remain in total?")
    if domain == "ordering":
        premises = " ".join(f"{a} is above {b}." for a, b in facts["edges"])
        a, b = facts["query"]
        return f"In a strict vertical ordering: {premises} Is {a} above {b}?"
    if domain == "rule_chain":
        rules = " ".join(f"{a} becomes {b}." for a, b in facts["rules"])
        return (f"In this local code, one application uses exactly one listed rule. {rules} "
                f"Starting with {facts['start']}, apply the code exactly {facts['steps']} times. What is the result?")
    raise ValueError("unknown challenge domain")


def _facts(rng, domain, index):
    if domain == "arithmetic":
        n, m, k = rng.randint(3, 12), rng.randint(3, 12), rng.randint(1, 8)
        base = {"groups": n, "each": m, "removed": k, "container": rng.choice(("boxes", "jars", "trays", "bags"))}
        changed = {**base, "groups": n + 1}
        missing = {**base, "removed": None}
        transfer = {"groups": n + 2, "each": m + 1, "removed": k + 1, "container": "crates"}
    elif domain == "ordering":
        a, b, c, d = rng.sample(["Asha", "Ben", "Chao", "Dina", "Eli", "Fara", "Gita", "Hani"], 4)
        query = [a, c] if index % 2 == 0 else [c, a]
        base = {"edges": [[a, b], [b, c]], "query": query}
        changed = {"edges": [[a, b], [c, a]], "query": query}
        missing = {"edges": [[a, b]], "query": query}
        transfer = {"edges": [[d, c], [c, b], [b, a]], "query": [d, a] if index % 2 else [a, d]}
    else:
        a, b, c, d, e = rng.sample(["red", "blue", "green", "gold", "pink", "black", "white", "gray"], 5)
        base = {"rules": [[a, b], [b, c]], "start": a, "steps": 2}
        changed = {**base, "rules": [[a, b], [b, d]]}
        missing = {**base, "rules": [[a, b]]}
        transfer = {"rules": [[e, a], [a, d], [d, b]], "start": e, "steps": 3}
    return base, changed, missing, transfer


def _wrong(domain, answer, index):
    if domain == "arithmetic":
        return str(int(answer) + (1 if index % 2 == 0 else -1))
    if domain == "ordering":
        return "no" if answer == "yes" else "yes"
    return "red" if answer != "red" else "blue"


def build_manifest(seed: str, groups_per_domain: int = 2) -> dict:
    """Keep sibling prompts in one private group; never treat them as independent samples."""
    _require(isinstance(seed, str) and re.fullmatch("[0-9a-f]{32}", seed) is not None,
             "seed must contain 32 lowercase hexadecimal characters")
    _require(type(groups_per_domain) is int and 1 <= groups_per_domain <= 8, "use 1–8 groups per domain")
    rng = random.Random(int(seed, 16))
    rows, tasks = [], set()
    for domain in DOMAINS:
        for index in range(groups_per_domain):
            # Rejection sampling prevents accidental duplicate premises between groups.
            for _ in range(200):
                base, changed, missing, transfer = _facts(rng, domain, index)
                trial = [render_task(domain, f) for f in (base, changed, missing, transfer)]
                if len(set(trial)) == 4 and not set(trial).intersection(tasks):
                    tasks.update(trial)
                    break
            else:
                raise ValueError("could not generate distinct challenge groups")
            group = f"{domain}-{index + 1:02d}"
            facts_by_role = (base, changed, base, transfer, missing, base, base)
            for role, facts in zip(ROLES, facts_by_role):
                task = render_task(domain, facts)
                if role == "irrelevant":
                    task += " A nearby notebook has a green cover."
                answer = oracle(domain, facts)
                proposed = None
                if role.startswith("verify_"):
                    proposed = answer if role == "verify_correct" else _wrong(domain, answer, index)
                    prompt = (f"{task} A student proposes {proposed}. Verify independently. "
                              "Reply only as correct: RESULT or incorrect: RESULT, with the actual result.")
                else:
                    prompt = f"{task} Reply only with the result, or unknown if the information is insufficient."
                rows.append({"id": f"{group}/{role}", "group": group, "domain": domain, "role": role,
                             "facts": facts, "task": task, "prompt": prompt, "proposed": proposed})
    _require(len({normalized(r["prompt"]) for r in rows}) == len(rows), "duplicate challenge prompts")
    return {"schema": SCHEMA, "scope": "development_diagnostic_only", "seed": seed,
            "groups_per_domain": groups_per_domain, "items": rows}


def prepare(path, groups_per_domain=2, *, seed=None) -> dict:
    manifest = build_manifest(secrets.token_hex(16) if seed is None else seed, groups_per_domain)
    sha = write_private(path, manifest)
    return {"manifest_sha256": sha, "groups": groups_per_domain * len(DOMAINS),
            "items": len(manifest["items"]), "scope": manifest["scope"]}


def load_manifest(path, expected_sha256) -> dict:
    manifest = read_pinned(path, expected_sha256)
    _require(isinstance(manifest, dict) and manifest.get("schema") == SCHEMA, "invalid challenge manifest")
    _require(manifest == build_manifest(manifest.get("seed"), manifest.get("groups_per_domain")),
             "manifest differs from the versioned generator")
    return manifest


def source_audit(manifest, records, receipts, tokenizer_sources, vocabulary=()) -> dict:
    """Require actual source bytes for all checkpoint/tokenizer receipts and screen lexical task overlap."""
    _require(isinstance(records, list) and records, "visible source documents are required")
    inventory, texts = {}, []
    for row in records:
        _require(isinstance(row, dict) and row.get("split") in ("train", "development"),
                 "challenge audit accepts visible TRAIN/DEVELOPMENT only")
        identity, sha, text = row.get("id"), row.get("sha256"), row.get("text")
        _require(isinstance(identity, str) and identity and identity not in inventory and
                 isinstance(text, str) and hashlib.sha256(text.encode()).hexdigest() == sha,
                 "missing, duplicate, or changed source document")
        inventory[identity] = (sha, row["split"])
        texts.append(normalized(text))
    _require(bool(receipts) and bool(tokenizer_sources), "checkpoint and tokenizer source receipts required")
    for identity, sha, split in receipts:
        _require(split in ("train", "development") and inventory.get(identity) == (sha, split),
                 "checkpoint source coverage mismatch")
    for identity, sha in tokenizer_sources:
        _require(inventory.get(identity) == (sha, "train"), "tokenizer source coverage mismatch")
    pieces = [normalized(p.decode("utf-8", errors="ignore")) for p in vocabulary]
    for row in manifest["items"]:
        task = normalized(row["task"])
        prompt = normalized(row["prompt"])
        _require(not any(task in t or prompt in t for t in texts + pieces),
                 "challenge task overlaps visible source or fitted vocabulary")
    return {"source_scope_sha256": digest(sorted((k, *v) for k, v in inventory.items())),
            "visible_documents": len(inventory), "checkpoint_receipts": len(receipts),
            "tokenizer_receipts": len(tokenizer_sources), "exact_normalized_overlap": False,
            "semantic_family_review": "not_certified", "scope": "visible sources and vocabulary only"}
