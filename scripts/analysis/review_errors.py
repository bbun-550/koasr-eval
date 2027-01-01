"""Draw paired WBS 4.1 review cases; keep all text-bearing outputs local."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

SPLITS = {"eval-clean": "002", "eval-other": "001", "zeroth-test": "001"}
GROUPS = ("decrease", "increase", "tie-error")
SEED = "koasr-wbs4.1-v1"
MODELS = ("small", "medium")
PROTOCOLS = ("P1", "P2", "P3")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def count(row):
    return sum(row[k] for k in ("substitutions", "deletions", "insertions"))


def group(small, medium):
    if medium < small:
        return "decrease"
    if medium > small:
        return "increase"
    return "tie-error" if small else None


def draw(pools, split, size=10):
    selected = []
    for label in GROUPS:
        ids = pools[label]
        if len(set(ids)) != len(ids) or len(ids) < size:
            raise ValueError("insufficient or duplicate candidates")

        def rank(key):
            return hashlib.sha256(f"{SEED}|{split}|{label}|{key}".encode()).digest(), key

        selected.extend((label, key) for key in sorted(ids, key=rank)[:size])
    return selected


def records(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def read_run(path, model, wanted=None):
    report = json.loads((path / "score-001/report.json").read_text())
    score = path / "score-001/scores.jsonl"
    pins = report["source_artifacts"]
    if (
        digest(score) != pins["scores_sha256"]
        or digest(path / "manifest.jsonl") != pins["manifest_sha256"]
        or report["report_kind"] != "evaluation"
        or report["model_id"] != f"mlx-community/whisper-{model}-mlx"
    ):
        raise ValueError("official source mismatch")
    primary = {}
    for row in records(score):
        key = row["sample_id"]
        if "Primary" not in row["analysis_sets"] or (wanted is not None and key not in wanted):
            continue
        if row["status"] != "scored" or row["run_id"] != report["run_id"]:
            raise ValueError("invalid Primary row")
        if wanted is None:
            if row["protocol_code"] == "P1":
                if key in primary:
                    raise ValueError("duplicate P1")
                primary[key] = row["reference_base"], count(row)
        else:
            protocols = primary.setdefault(key, {})
            if row["protocol_code"] in protocols:
                raise ValueError("duplicate protocol")
            protocols[row["protocol_code"]] = row
    if wanted is None and len(primary) != report["protocol_results"]["P1"]["included_samples"]:
        raise ValueError("incomplete Primary")
    if wanted is not None and (
        set(primary) != wanted or any(set(p) != set(PROTOCOLS) for p in primary.values())
    ):
        raise ValueError("incomplete review inputs")
    return primary, pins


def extract(runs, out):
    cases, totals = [], {}
    for split, attempt in SPLITS.items():
        paths = [runs / f"wbs-3.3-{split}-{m}-{attempt}" for m in MODELS]
        (a, ap), (b, bp) = [read_run(p, m) for p, m in zip(paths, MODELS)]
        if ap["manifest_sha256"] != bp["manifest_sha256"] or a.keys() != b.keys():
            raise ValueError("unpaired manifests")
        pools = {g: [] for g in GROUPS}
        for key, (ref, n) in a.items():
            if ref != b[key][0]:
                raise ValueError("unpaired reference")
            label = group(n, b[key][1])
            if label:
                pools[label].append(key)
        selected = draw(pools, split)
        wanted = {k for _, k in selected}
        full = [read_run(p, m, wanted)[0] for p, m in zip(paths, MODELS)]
        manifests = {
            r["sample_id"]: r
            for r in records(paths[0] / "manifest.jsonl")
            if r["sample_id"] in wanted
        }
        totals[split] = {label: len(ids) for label, ids in pools.items()}
        for label, key in selected:
            cases.append(
                {
                    "case": f"R{len(cases) + 1:03}",
                    "sample_id": key,
                    "split": split,
                    "group": label,
                    "manifest": manifests[key],
                    "source_sha256": [ap, bp],
                    **{m: data[key] for m, data in zip(MODELS, full)},
                }
            )
    out.mkdir(parents=True, exist_ok=False)
    with (out / "cases.jsonl").open("x") as stream:
        for case in cases:
            print(json.dumps(case, ensure_ascii=False), file=stream)
    (out / "pool-counts.json").write_text(json.dumps(totals, indent=2) + "\n")


def validate(cases, reviews):
    by_id = {r["case"]: r for r in reviews}
    if len(by_id) != len(reviews) or set(by_id) != {c["case"] for c in cases}:
        raise ValueError("missing or duplicate review")
    if len(by_id) != len(cases) or len({(c["split"], c["sample_id"]) for c in cases}) != len(cases):
        raise ValueError("duplicate case or utterance")
    counts = Counter()
    for c in cases:
        g = group(*(count(c[m]["P1"]) for m in MODELS))
        if g is None or g != c["group"]:
            raise ValueError("wrong stratum")
        r = by_id[c["case"]]
        if any(r[k] != c[k] for k in ("split", "sample_id", "group")):
            raise ValueError("review identity mismatch")
        if (
            not r["observation"].strip()
            or r["action"] not in ("완료", "원음", "정답·원음")
            or (r["action"] != "완료") != bool(r["reason"].strip())
        ):
            raise ValueError("invalid review or referral reason")
        counts[c["split"], g] += 1
    if counts != Counter({(s, g): 10 for s in SPLITS for g in GROUPS}):
        raise ValueError("incomplete strata")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    if args.validate:
        with (args.out / "reviews.csv").open(encoding="utf-8-sig", newline="") as stream:
            validate(list(records(args.out / "cases.jsonl")), list(csv.DictReader(stream)))
    else:
        extract(args.runs, args.out)
