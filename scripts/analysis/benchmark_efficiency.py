"""Paired M1 Pro efficiency experiment using the six completed WBS 3.3 runs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import random
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

from koasr_eval.data.inference_audio import audio_payloads, verified_pcm
from koasr_eval.data.manifest import CONFIG_NAMES, file_sha256
from koasr_eval.models.mlx_asr import MlxAsr
from koasr_eval.models.mlx_whisper import WINDOW_RECOVERY, MlxWhisper

SPLITS = {"eval-clean": "002", "eval-other": "001", "zeroth-test": "001"}
SEED = 340100
GIB = 2**30
FOUR = ("small", "medium", "qwen", "cohere")
ORDERS = (
    ("small", "medium", "cohere", "qwen"),
    ("medium", "qwen", "small", "cohere"),
    ("qwen", "cohere", "medium", "small"),
    ("cohere", "small", "qwen", "medium"),
)


def save(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)


def load(path):
    return json.loads(path.read_text())


def selection(rows):
    ordered = sorted(rows, key=lambda row: (row["sample_count"], row["sample_id"]))
    rng = random.Random(SEED)
    chosen = []
    for index in range(4):
        group = ordered[len(rows) * index // 4 : len(rows) * (index + 1) // 4]
        chosen.extend(rng.sample([row["sample_id"] for row in group], 25))
    warm = rng.sample(sorted({row["sample_id"] for row in rows} - set(chosen)), 3)
    return chosen, warm


def prepare(args, split, cache, out):
    configs = {}
    pins = {}
    estimates = {}
    for name in ("small", "medium"):
        run = args.assets / "outputs/runs" / f"wbs-3.3-{split}-{name}-{SPLITS[split]}"
        meta = load(run / "run.json")
        manifest = run / "manifest.jsonl"
        config = run / "resolved-config.yaml"
        if (
            meta["status"] != "completed"
            or file_sha256(manifest) != meta["manifest_sha256"]
            or file_sha256(config) != meta["resolved_config_sha256"]
        ):
            raise ValueError("invalid official run")
        pins[name] = meta["manifest_sha256"]
        configs[name] = yaml.safe_load(config.read_text())["model"]
        rows = [json.loads(line) for line in manifest.read_text().splitlines()]
        measured, warm = selection(rows)
        seconds = {
            r["sample_id"]: r["inference_seconds"]
            for r in map(json.loads, (run / "predictions.jsonl").read_text().splitlines())
        }
        estimates[name] = sum(seconds[key] for key in measured) * 4
    if pins["small"] != pins["medium"]:
        raise ValueError("unpaired manifests")
    wanted = set(measured + warm)
    selected = {row["sample_id"]: row for row in rows if row["sample_id"] in wanted}
    dataset = rows[0]["dataset_id"]
    contract = yaml.safe_load(
        (args.assets / "configs/datasets" / CONFIG_NAMES[dataset]).read_text()
    )
    for row, payload in audio_payloads(args.data_root, selected, contract):
        pcm = verified_pcm(row, payload)
        (cache / row["decoded_pcm_sha256"]).write_bytes(pcm)
    plan = {
        "split": split,
        "manifest_sha256": pins["small"],
        "seed": SEED,
        "models": configs,
        "warm": warm,
        "measured": measured,
        "estimated_seconds": estimates,
        "audio": {
            key: {"sha256": row["decoded_pcm_sha256"], "seconds": row["sample_count"] / 16000}
            for key, row in selected.items()
        },
        "script_sha256": file_sha256(Path(__file__)),
    }
    if args.baseline:
        baseline_path = args.baseline / split / "plan.json"
        original = load(baseline_path)
        for key in ("split", "seed", "manifest_sha256", "audio", "warm", "measured", "models"):
            if plan[key] != original[key]:
                raise ValueError(f"WBS 3.4 plan mismatch: {key}")
        plan["baseline_plan_sha256"] = file_sha256(baseline_path)
        plan["orders"] = ORDERS
        plan["expected_text"] = {}
        plan["environments"] = {}
        for model in FOUR:
            folder = (
                f"wbs-3.3-{split}-{model}-{SPLITS[split]}"
                if model in ("small", "medium")
                else f"formal-{split}-{model}-001"
            )
            run = args.assets / "outputs/runs" / folder
            report = load(run / "score-001/report.json")
            pins = report["source_artifacts"]
            if (
                report["status"] != "completed"
                or report["report_kind"] != "evaluation"
                or pins["manifest_sha256"] != plan["manifest_sha256"]
                or any(
                    file_sha256(run / f) != pins[k]
                    for f, k in (
                        ("manifest.jsonl", "manifest_sha256"),
                        ("predictions.jsonl", "predictions_sha256"),
                        ("resolved-config.yaml", "resolved_config_sha256"),
                    )
                )
            ):
                raise ValueError("official inputs differ")
            cfg = yaml.safe_load((run / "resolved-config.yaml").read_text())["model"]
            if any(report[k] != cfg[k] for k in ("model_id", "model_revision")):
                raise ValueError("unexpected model revision")
            plan["models"][model] = cfg
            plan["environments"][model] = load(run / "inference-environment.json")
            expected = {}
            seconds = 0.0
            for line in (run / "predictions.jsonl").read_text().splitlines():
                row = json.loads(line)
                key = row["sample_id"]
                if key in wanted:
                    if row["status"] != "ok" or key in expected:
                        raise ValueError("invalid official prediction")
                    expected[key] = hashlib.sha256(row["hypothesis_raw"].encode()).hexdigest()
                    if key in measured:
                        seconds += row["inference_seconds"]
            if expected.keys() != wanted:
                raise ValueError("incomplete official predictions")
            plan["expected_text"][model] = expected
            estimates[model] = seconds * 4
    save(out / "plan.json", plan)
    print(split, "estimated inference minutes", round(sum(estimates.values()) / 60, 1), flush=True)


def power():
    status = subprocess.check_output(["pmset", "-g", "batt"], text=True)
    settings = subprocess.check_output(["pmset", "-g", "custom"], text=True)
    ac = settings.partition("AC Power:")[2].splitlines()
    if "'AC Power'" not in status or not any(s.split() == ["lowpowermode", "0"] for s in ac):
        raise RuntimeError("requires AC power with low-power mode disabled")
    return status.splitlines()[0]


def worker(args):
    import mlx.core as mx

    info = mx.device_info()
    if info["device_name"] != "Apple M1 Pro":
        raise RuntimeError("unexpected device")
    before = power()
    plan = load(args.output / "plan.json")
    config = plan["models"][args.model]
    checkpoint = f"whisper-{args.model}-{config['model_revision'][:7]}"
    whisper = args.model in ("small", "medium")
    if whisper:
        model = MlxWhisper(config, args.assets / "checkpoints" / checkpoint)
    else:
        snapshot = args.hub / ("models--" + config["model_id"].replace("/", "--")) / "snapshots"
        model = MlxAsr(config, snapshot / config["model_revision"])
    if "environments" in plan and model.versions != plan["environments"][args.model]["packages"]:
        raise ValueError("runtime differs from the official model environment")
    ids = plan["measured"].copy()
    random.Random(SEED + args.round).shuffle(ids)
    if args.round == 0:
        ids = ids[:4]
    pcm = {}
    for key in plan["warm"] + ids:
        digest = plan["audio"][key]["sha256"]
        data = (args.cache / digest).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("PCM mismatch")
        pcm[key] = data
    for key in plan["warm"]:
        model.transcribe(pcm[key])
    mx.synchronize()
    baseline = mx.get_active_memory()
    mx.reset_peak_memory()
    recovered = model.recovered_windows if whisper else 0
    records = []
    for key in ids:
        audio = pcm[key]
        mx.synchronize()
        start = time.perf_counter_ns()
        transcript = model.transcribe(audio)
        mx.synchronize()
        elapsed = (time.perf_counter_ns() - start) / 1e9
        records.append(
            {
                "id": key,
                "audio_s": plan["audio"][key]["seconds"],
                "latency_s": elapsed,
                "text_sha256": hashlib.sha256(transcript.encode()).hexdigest(),
            }
        )
    peak = mx.get_peak_memory()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on Darwin
    if not 0 < baseline <= peak or rss <= 0 or any(r["latency_s"] <= 0 for r in records):
        raise ValueError("invalid timer or memory counters")
    result = {
        "records": records,
        "baseline_bytes": baseline,
        "peak_bytes": peak,
        "rss_bytes": rss,
        "round": args.round,
        "model": args.model,
        "hardware": info,
        "plan_sha256": file_sha256(args.output / "plan.json"),
        "packages": model.versions,
        "python": platform.python_version(),
        "os": platform.platform(),
        "recovery_policy": WINDOW_RECOVERY if whisper else None,
        "recovered_windows": model.recovered_windows - recovered if whisper else 0,
        "power": [before, power()],
    }
    save(args.output / f"round-{args.round}-{args.model}.json", result)


def percentile(values, fraction):
    values = sorted(values)
    position = (len(values) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (position - low) * (values[high] - values[low])


def paired(out, iteration):
    plan = load(out / "plan.json")
    expected = plan["measured"].copy()
    random.Random(SEED + iteration).shuffle(expected)
    if not iteration:
        expected = expected[:4]
    result = {}
    for name in FOUR if "orders" in plan else ("small", "medium"):
        row = load(out / f"round-{iteration}-{name}.json")
        if (
            row["model"] != name
            or row["round"] != iteration
            or row["plan_sha256"] != file_sha256(out / "plan.json")
            or [r["id"] for r in row["records"]] != expected
        ):
            raise ValueError("unpaired observations")
        if "expected_text" in plan and any(
            r["text_sha256"] != plan["expected_text"][name][r["id"]]
            or r["audio_s"] != plan["audio"][r["id"]]["seconds"]
            for r in row["records"]
        ):
            raise ValueError(f"{name} transcription or duration differs from the official run")
        lat = [r["latency_s"] for r in row["records"]]
        result[name] = {
            "rtf": sum(lat) / sum(plan["audio"][key]["seconds"] for key in expected),
            "p50_ms": percentile(lat, 0.5) * 1000,
            "p95_ms": percentile(lat, 0.95) * 1000,
            "mlx_peak_gib": row["peak_bytes"] / GIB,
            "rss_peak_gib": row["rss_bytes"] / GIB,
        }
    return result


def summarize(out):
    rounds = [paired(out, i) for i in range(1, 5)]
    table = {}
    for model in rounds[0]:
        row = {}
        for metric in rounds[0][model]:
            values = [item[model][metric] for item in rounds]
            row[metric] = statistics.median(values)
            if metric == "rtf":
                row["rtf_min"] = min(values)
                row["rtf_max"] = max(values)
            if metric.endswith("_gib"):
                row[metric + "_max"] = max(values)
        table[model] = row
    if "qwen" in table:
        for model in FOUR:
            table[model + "/medium"] = {k: v / table["medium"][k] for k, v in table[model].items()}
    else:
        table["medium/small"] = {k: table["medium"][k] / v for k, v in table["small"].items()}
    with (out / "comparison.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["model", *table["small"]])
        writer.writeheader()
        for model, row in table.items():
            writer.writerow({"model": model, **row})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "data-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="WBS 3.4 run root for four-model mode")
    parser.add_argument("--asr-python", default=sys.executable, help="pinned mlx-audio Python")
    parser.add_argument("--hub", type=Path, default=Path.home() / ".cache/huggingface/hub")
    parser.add_argument("--model", choices=FOUR)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--round", type=int, choices=range(5))
    args = parser.parse_args()
    if args.model:
        worker(args)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as directory:
        cache = Path(directory)
        for split in SPLITS:
            out = args.output / split
            out.mkdir()
            prepare(args, split, cache, out)
        for stage in ([0], range(1, 5)):
            for split in SPLITS:
                out = args.output / split
                for i in stage:
                    models = ("medium", "small") if i in (2, 3) else ("small", "medium")
                    if args.baseline:
                        models = ORDERS[i - 1] if i else FOUR
                    for model in models:
                        print(split, "round", i, model, flush=True)
                        subprocess.run(
                            [
                                sys.executable if model in ("small", "medium") else args.asr_python,
                                __file__,
                                "--assets",
                                str(args.assets),
                                "--data-root",
                                str(args.data_root),
                                "--output",
                                str(out),
                                "--hub",
                                str(args.hub),
                                "--cache",
                                str(cache),
                                "--round",
                                str(i),
                                "--model",
                                model,
                            ],
                            check=True,
                        )
                    paired(out, i)
                if stage != [0]:
                    summarize(out)
            if stage == [0]:
                print("All pilot runs validated", flush=True)


if __name__ == "__main__":
    main()
