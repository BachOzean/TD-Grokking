#!/usr/bin/env python3
import argparse
import json
import math
import os
import re
from collections import Counter, defaultdict


QUESTION_RE = re.compile(r"user\n(.*?)\nassistant\n?$", re.S)


def iter_rollout_rows(rollout_dir: str):
    files = sorted(
        [name for name in os.listdir(rollout_dir) if name.endswith(".jsonl")],
        key=lambda name: int(name[:-6]),
    )
    for name in files:
        step = int(name[:-6])
        path = os.path.join(rollout_dir, name)
        with open(path) as f:
            for line in f:
                yield step, json.loads(line)


def phase_name(step: int) -> str:
    if 1 <= step <= 10:
        return "early"
    if 11 <= step <= 30:
        return "mid"
    return "late"


def extract_question(chat_text: str) -> str:
    match = QUESTION_RE.search(chat_text or "")
    return match.group(1).strip() if match else ""


def percentile(values: list[int], q: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    pos = (len(values) - 1) * q
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return float(values[low])
    weight = pos - low
    return values[low] * (1 - weight) + values[high] * weight


def classify_end(output: str, has_boxed: bool) -> str:
    tail = (output or "").rstrip()
    if has_boxed:
        return "boxed"
    if not tail:
        return "empty"

    endings = ("$$", "}", "]", ")", ".", "。", "!", "！", "?", "？")
    if tail.endswith(endings):
        return "closed_no_boxed"
    if tail.endswith(("=", "+", "-", "*", "/", "^", ":", "：", ",", "，", ";", "；")):
        return "open_operator"
    if tail.endswith(("$", "\\(", "\\[")):
        return "open_math"
    if tail[-1] in "([{":
        return "open_bracket"
    if re.search(r"[A-Za-z0-9\u4e00-\u9fff]$", tail):
        return "mid_word"
    return "other"


def parse_training_log(path: str) -> dict[int, dict[str, float]]:
    metrics_by_step: dict[int, dict[str, float]] = {}
    key_patterns = {
        "score_mean": "critic/score/mean",
        "response_length_mean": "response_length/mean",
        "response_length_max": "response_length/max",
        "clip_ratio": "response_length/clip_ratio",
    }

    def extract_metric(line: str, key: str):
        match = re.search(re.escape(key) + r":(?:np\.float64\()?([0-9eE+\-.]+)", line)
        if not match:
            return None
        try:
            return float(match.group(1))
        except Exception:
            return None

    with open(path) as f:
        for line in f:
            step_match = re.search(r"training/global_step:(\d+)", line)
            if not step_match:
                continue
            step = int(step_match.group(1))
            metrics = metrics_by_step.setdefault(step, {})
            for out_key, raw_key in key_patterns.items():
                value = extract_metric(line, raw_key)
                if value is not None:
                    metrics[out_key] = value
    return metrics_by_step


def summarize_rows(rows: list[dict], long_threshold: float, suspicious_threshold: float) -> dict:
    if not rows:
        return {}
    char_lengths = sorted(row["output_chars"] for row in rows)
    very_long = [row for row in rows if row["output_chars"] >= long_threshold]
    suspicious = [row for row in rows if row["output_chars"] >= suspicious_threshold and row["ends_midstream"]]

    summary = {
        "n": len(rows),
        "acc": sum(1 for row in rows if row["acc"]) / len(rows),
        "no_boxed_rate": sum(1 for row in rows if not row["has_boxed"]) / len(rows),
        "midstream_end_rate": sum(1 for row in rows if row["ends_midstream"]) / len(rows),
        "mean_output_chars": sum(row["output_chars"] for row in rows) / len(rows),
        "p90_output_chars": percentile(char_lengths, 0.9),
        "p95_output_chars": percentile(char_lengths, 0.95),
        "very_long_rate": len(very_long) / len(rows),
        "very_long_acc": sum(1 for row in very_long if row["acc"]) / len(very_long) if very_long else 0.0,
        "very_long_no_boxed_rate": sum(1 for row in very_long if not row["has_boxed"]) / len(very_long) if very_long else 0.0,
        "suspicious_truncation_rate": len(suspicious) / len(rows),
        "suspicious_truncation_acc": sum(1 for row in suspicious if row["acc"]) / len(suspicious) if suspicious else 0.0,
        "suspicious_truncation_no_boxed_rate": sum(1 for row in suspicious if not row["has_boxed"]) / len(suspicious) if suspicious else 0.0,
    }
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in summary.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout-dir", required=True)
    parser.add_argument("--training-log")
    parser.add_argument("--show-samples", type=int, default=8)
    args = parser.parse_args()

    raw_rows = []
    for step, row in iter_rollout_rows(args.rollout_dir):
        output = row.get("output", "")
        question = extract_question(row.get("input", ""))
        has_boxed = "\\boxed{" in output
        end_category = classify_end(output, has_boxed)
        ends_midstream = end_category in {"open_operator", "open_math", "open_bracket", "mid_word", "other"} and not has_boxed

        raw_rows.append(
            {
                "step": step,
                "phase": phase_name(step),
                "acc": bool(row.get("acc")),
                "score": float(row.get("score", 0.0)),
                "pred": row.get("pred"),
                "gt": row.get("gts"),
                "question": question,
                "question_chars": len(question),
                "output_chars": len(output),
                "output_lines": output.count("\n") + (1 if output else 0),
                "has_boxed": has_boxed,
                "end_category": end_category,
                "ends_midstream": ends_midstream,
                "output_tail": output[-200:].replace("\n", " "),
            }
        )

    all_lengths = sorted(row["output_chars"] for row in raw_rows)
    long_threshold = percentile(all_lengths, 0.95)
    suspicious_threshold = percentile(all_lengths, 0.9)

    for row in raw_rows:
        row["very_long"] = row["output_chars"] >= long_threshold
        row["suspicious_truncation"] = row["output_chars"] >= suspicious_threshold and row["ends_midstream"]

    by_phase = defaultdict(list)
    by_step = defaultdict(list)
    for row in raw_rows:
        by_phase[row["phase"]].append(row)
        by_step[row["step"]].append(row)

    print("=== Thresholds ===")
    print(
        json.dumps(
            {
                "p90_output_chars": round(suspicious_threshold, 2),
                "p95_output_chars": round(long_threshold, 2),
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    print("\n=== Aggregate ===")
    print(json.dumps(summarize_rows(raw_rows, long_threshold, suspicious_threshold), ensure_ascii=False, indent=2))

    print("\n=== By Phase ===")
    for phase in ["early", "mid", "late"]:
        print(f"{phase}:")
        print(json.dumps(summarize_rows(by_phase[phase], long_threshold, suspicious_threshold), ensure_ascii=False, indent=2))

    print("\n=== Late End Categories (incorrect only) ===")
    late_fail_counts = Counter(row["end_category"] for row in by_phase["late"] if not row["acc"])
    print(json.dumps(late_fail_counts.most_common(8), ensure_ascii=False, indent=2))

    print("\n=== Suspicious Truncation Samples ===")
    suspicious_rows = [row for row in raw_rows if row["suspicious_truncation"]]
    suspicious_rows.sort(key=lambda row: (-row["output_chars"], row["step"]))
    for row in suspicious_rows[: args.show_samples]:
        print(
            json.dumps(
                {
                    "step": row["step"],
                    "phase": row["phase"],
                    "acc": row["acc"],
                    "output_chars": row["output_chars"],
                    "question_chars": row["question_chars"],
                    "end_category": row["end_category"],
                    "question": row["question"],
                    "pred": row["pred"],
                    "gt": row["gt"],
                    "output_tail": row["output_tail"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )

    if args.training_log:
        log_metrics = parse_training_log(args.training_log)
        joined = []
        for step, rows in sorted(by_step.items()):
            metrics = log_metrics.get(step)
            if not metrics:
                continue
            char_lengths = sorted(row["output_chars"] for row in rows)
            joined.append(
                {
                    "step": step,
                    "score_mean": metrics.get("score_mean"),
                    "clip_ratio": metrics.get("clip_ratio"),
                    "response_length_mean": metrics.get("response_length_mean"),
                    "char_mean": sum(row["output_chars"] for row in rows) / len(rows),
                    "char_p95": percentile(char_lengths, 0.95),
                    "acc": sum(1 for row in rows if row["acc"]) / len(rows),
                    "no_boxed_rate": sum(1 for row in rows if not row["has_boxed"]) / len(rows),
                    "midstream_end_rate": sum(1 for row in rows if row["ends_midstream"]) / len(rows),
                    "suspicious_truncation_rate": sum(1 for row in rows if row["suspicious_truncation"]) / len(rows),
                }
            )

        def corr(xs: list[float], ys: list[float]) -> float:
            n = len(xs)
            if n < 2:
                return 0.0
            mean_x = sum(xs) / n
            mean_y = sum(ys) / n
            cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
            var_x = sum((x - mean_x) ** 2 for x in xs)
            var_y = sum((y - mean_y) ** 2 for y in ys)
            if var_x <= 0 or var_y <= 0:
                return 0.0
            return cov / math.sqrt(var_x * var_y)

        print("\n=== Step-Level Correlations With Log Clip Ratio ===")
        clip_rows = [row for row in joined if row.get("clip_ratio") is not None]
        clip_values = [row["clip_ratio"] for row in clip_rows]
        correlation_report = {
            "corr_clip_ratio_vs_acc": corr(clip_values, [row["acc"] for row in clip_rows]),
            "corr_clip_ratio_vs_no_boxed_rate": corr(clip_values, [row["no_boxed_rate"] for row in clip_rows]),
            "corr_clip_ratio_vs_midstream_end_rate": corr(clip_values, [row["midstream_end_rate"] for row in clip_rows]),
            "corr_clip_ratio_vs_suspicious_truncation_rate": corr(
                clip_values, [row["suspicious_truncation_rate"] for row in clip_rows]
            ),
            "corr_clip_ratio_vs_char_p95": corr(clip_values, [row["char_p95"] for row in clip_rows]),
        }
        print(json.dumps({k: round(v, 4) for k, v in correlation_report.items()}, ensure_ascii=False, indent=2))

        print("\n=== Top Steps By Clip Ratio ===")
        top_steps = sorted(
            clip_rows,
            key=lambda row: (row["clip_ratio"], row["midstream_end_rate"], row["char_p95"]),
            reverse=True,
        )[:10]
        for row in top_steps:
            print(
                json.dumps(
                    {
                        "step": row["step"],
                        "clip_ratio": round(row["clip_ratio"], 4),
                        "score_mean": round(row["score_mean"], 4) if row["score_mean"] is not None else None,
                        "response_length_mean": round(row["response_length_mean"], 2)
                        if row["response_length_mean"] is not None
                        else None,
                        "acc": round(row["acc"], 4),
                        "no_boxed_rate": round(row["no_boxed_rate"], 4),
                        "midstream_end_rate": round(row["midstream_end_rate"], 4),
                        "suspicious_truncation_rate": round(row["suspicious_truncation_rate"], 4),
                        "char_p95": round(row["char_p95"], 2),
                    },
                    ensure_ascii=False,
                )
            )


if __name__ == "__main__":
    main()
