#!/usr/bin/env python3
"""Judge agent distillation output from regenerate_train_data.py --regen-last-turn.

Text-level checks that need no target model and no features; run it on the
regenerated JSONL before spending storage on prepare_hidden_states. Each pass
(e.g. one greedy, two sampled) is read on its own and then compared with the
others on the prompts they share.

Per pass:
  accounting   success / error / skipped, missing prompts, top failure reasons
  turn type    tool_call vs final_answer, and how often the target chose what
               the original trajectory did (a difference is not an error: the
               target's own choice is what distillation wants)
  tool calls   unknown tool, missing required / unknown parameter, value type
               against the schema, and true/false/null values (the chat
               template renders them as Python literals -- see
               check_chat_format_consistency.py)
  lengths      reasoning / content / completion, and how close to --max-tokens
  degeneration repetition loops in reasoning or content, empty reasoning in a
               thinking run, answer language unlike the user's
Across passes, on shared prompt ids: identical turns, same turn type, same tool
call, and text similarity -- how much a sampled pass adds over the greedy one.

With --tokenizer-path, lengths are in tokens and --count-prompt-tokens also
renders every prompt to estimate offline-feature storage (DSpark stores five
auxiliary layers plus the last hidden state per token, in bf16).

  python scripts/evaluate_agent_distill.py \\
      --pass t0='/out/agent_t0_part_*.jsonl' \\
      --pass s1='/out/agent_s1_part_*.jsonl' \\
      --pass s2='/out/agent_s2_part_*.jsonl' \\
      --prompts /data/agent_prompts.jsonl \\
      --tokenizer-path /path/to/Qwen3.8-27B --count-prompt-tokens \\
      --max-tokens 8192 --output agent_distill_report.json

A pass pattern matches its _error / _skipped files too; they are counted, not
evaluated.
"""

from __future__ import annotations

import argparse
import difflib
import glob
import itertools
import json
import os
import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Tuple

JSON_TYPES = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
    "null": (type(None),),
}
CJK = re.compile(r"[㐀-鿿豈-﫿]")
FEATURE_LAYERS = 6  # DSpark: five auxiliary layers + the target's last layer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--pass",
        dest="passes",
        action="append",
        required=True,
        metavar="NAME=GLOB",
        help="one regenerated pass; repeat for each (t0=..., s1=..., s2=...)",
    )
    parser.add_argument("--prompts", help="build_agent_distill_prompts.py output, for coverage")
    parser.add_argument("--tokenizer-path", help="measure lengths in tokens")
    parser.add_argument(
        "--count-prompt-tokens",
        action="store_true",
        help="render every prompt with the tokenizer to estimate feature storage",
    )
    parser.add_argument("--hidden-size", type=int, help="default: read from the tokenizer dir")
    parser.add_argument("--max-tokens", type=int, help="the --max-tokens the passes ran with")
    parser.add_argument("--loop-threshold", type=float, default=0.3)
    parser.add_argument("--examples", type=int, default=5, help="ids to print per finding")
    parser.add_argument("--output", help="write the report as JSON")
    return parser.parse_args()


# ----------------------------------------------------------------------------
# reading


def iter_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def file_kind(path: str) -> str:
    stem = os.path.splitext(os.path.basename(path))[0]
    if stem.endswith("_error"):
        return "error"
    if stem.endswith("_skipped"):
        return "skipped"
    return "success"


def load_pass(pattern: str) -> Dict[str, List[Dict[str, Any]]]:
    paths = sorted(glob.glob(pattern)) or ([pattern] if os.path.exists(pattern) else [])
    if not paths:
        raise SystemExit(f"no file matches {pattern!r}")
    rows: Dict[str, List[Dict[str, Any]]] = {"success": [], "error": [], "skipped": []}
    for path in paths:
        kind = file_kind(path)
        for row in iter_jsonl(path):
            status = row.get("status")
            rows[status if kind == "success" and status in rows else kind].append(row)
    return rows


def row_id(row: Dict[str, Any], index: int) -> str:
    return str(row.get("id", f"#{index}"))


def as_json(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def tool_schemas(tools: Any) -> Dict[str, Dict[str, Any]]:
    schemas = {}
    for tool in as_json(tools) or []:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function", tool)
        name = function.get("name")
        if isinstance(name, str):
            schemas[name] = function.get("parameters") or {}
    return schemas


def turn_calls(turn: Dict[str, Any]) -> List[Tuple[str, Any]]:
    calls = []
    for call in as_json(turn.get("tool_calls")) or []:
        function = (call or {}).get("function") or {}
        calls.append((function.get("name"), as_json(function.get("arguments"))))
    return calls


# ----------------------------------------------------------------------------
# per-turn checks


def check_call(name: Any, arguments: Any, schemas: Dict[str, Dict[str, Any]]) -> List[str]:
    """Return what is wrong with one tool call against the row's schemas."""
    problems = []
    if name not in schemas:
        return ["unknown_tool"]
    if not isinstance(arguments, dict):
        return ["arguments_not_object"]
    parameters = schemas[name]
    properties = parameters.get("properties") or {}
    for required in parameters.get("required") or []:
        if required not in arguments:
            problems.append("missing_required")
            break
    if properties and any(key not in properties for key in arguments):
        problems.append("unknown_parameter")
    for key, value in arguments.items():
        spec = properties.get(key) or {}
        expected = spec.get("type")
        if isinstance(expected, str):
            expected = [expected]
        if isinstance(expected, list) and expected:
            allowed = tuple(t for e in expected for t in JSON_TYPES.get(e, ()))
            is_bool = isinstance(value, bool)
            if allowed and (
                not isinstance(value, allowed)
                or (is_bool and "boolean" not in expected)
            ):
                problems.append("type_mismatch")
                break
    if any(value is None or isinstance(value, bool) for value in arguments.values()):
        problems.append("python_literal")
    return problems


def repeated_ngram_fraction(text: str, n: int = 32, step: int = 4) -> float:
    """Share of character n-grams that already occurred; ~0 for normal text."""
    if len(text) < n * 4:
        return 0.0
    grams = [text[i : i + n] for i in range(0, len(text) - n + 1, step)]
    return 1.0 - len(set(grams)) / len(grams)


def cjk_ratio(text: str) -> float:
    visible = [ch for ch in text if not ch.isspace()]
    if not visible:
        return 0.0
    return sum(1 for ch in visible if CJK.match(ch)) / len(visible)


def last_user_text(conversations: List[Dict[str, Any]]) -> str:
    for message in reversed(conversations):
        if message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, list):
                content = " ".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                )
            return content if isinstance(content, str) else ""
    return ""


def turn_signature(turn: Dict[str, Any]) -> str:
    return json.dumps(
        {
            "reasoning": (turn.get("reasoning_content") or "").strip(),
            "content": (turn.get("content") or "").strip(),
            "calls": turn_calls(turn),
        },
        sort_keys=True,
        ensure_ascii=False,
    )


def turn_text(turn: Dict[str, Any]) -> str:
    calls = json.dumps(turn_calls(turn), ensure_ascii=False) if turn.get("tool_calls") else ""
    return "\n".join(
        part
        for part in (turn.get("reasoning_content") or "", turn.get("content") or "", calls)
        if part
    )


# ----------------------------------------------------------------------------
# summaries


def describe(values: List[float]) -> Dict[str, Any]:
    if not values:
        return {"n": 0}
    ordered = sorted(values)

    def pick(q: float) -> float:
        return ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1) + 0.5))]

    return {
        "n": len(ordered),
        "mean": round(sum(ordered) / len(ordered), 1),
        "p50": pick(0.5),
        "p90": pick(0.9),
        "p99": pick(0.99),
        "max": ordered[-1],
    }


def failure_reasons(rows: List[Dict[str, Any]], top: int = 5) -> List[Tuple[str, int]]:
    reasons = Counter(
        re.sub(r"\d+", "N", str(row.get("error", "")))[:120] for row in rows
    )
    return reasons.most_common(top)


class Measure:
    """Lengths in tokens when a tokenizer is given, else in characters."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.unit = "tokens" if tokenizer is not None else "chars"

    def __call__(self, text: str) -> int:
        if not text:
            return 0
        if self.tokenizer is None:
            return len(text)
        return len(self.tokenizer(text, add_special_tokens=False).input_ids)


def evaluate_pass(
    name: str,
    rows: Dict[str, List[Dict[str, Any]]],
    prompt_ids: Optional[set],
    measure: Measure,
    args: argparse.Namespace,
) -> Tuple[Dict[str, Any], List[int]]:
    """Return the pass's report and each success row's completion length."""
    success = rows["success"]
    failed = sum(len(v) for k, v in rows.items() if k != "success")
    total = len(success) + failed
    report: Dict[str, Any] = {
        "rows": total,
        "success": len(success),
        "error": len(rows.get("error", [])),
        "skipped": len(rows.get("skipped", [])),
        "error_reasons": failure_reasons(rows.get("error", [])),
        "skipped_reasons": failure_reasons(rows.get("skipped", [])),
    }
    if prompt_ids is not None:
        seen = {
            row_id(row, i)
            for kind_rows in rows.values()
            for i, row in enumerate(kind_rows)
        }
        report["missing_prompts"] = len(prompt_ids - seen)

    types: Counter = Counter()
    choice: Counter = Counter()
    call_problems: Counter = Counter()
    calls_total = 0
    rows_with_bad_call = 0
    multi_call_rows = 0
    reasoning_lengths, content_lengths, completion_lengths = [], [], []
    near_limit = 0
    empty_reasoning = 0
    thinking_rows = 0
    loops, language = [], []
    examples: Dict[str, List[str]] = {}

    def note(finding: str, rid: str) -> None:
        bucket = examples.setdefault(finding, [])
        if len(bucket) < args.examples:
            bucket.append(rid)

    for index, row in enumerate(success):
        rid = row_id(row, index)
        conversations = row.get("conversations") or []
        turn = conversations[-1] if conversations else {}
        calls = turn_calls(turn)
        kind = "tool_call" if calls else "final_answer"
        types[kind] += 1
        expected = row.get("split_type")
        if expected in ("tool_call", "final_answer"):
            choice[f"{expected}->{kind}"] += 1

        if calls:
            schemas = tool_schemas(row.get("tools"))
            calls_total += len(calls)
            multi_call_rows += len(calls) > 1
            bad = False
            for call_name, arguments in calls:
                for problem in check_call(call_name, arguments, schemas):
                    call_problems[problem] += 1
                    note(problem, rid)
                    bad = bad or problem != "python_literal"
            rows_with_bad_call += bad

        reasoning = turn.get("reasoning_content")
        if "reasoning_content" in turn:
            thinking_rows += 1
            if not (reasoning or "").strip():
                empty_reasoning += 1
                note("empty_reasoning", rid)
        content = turn.get("content") or ""
        reasoning_tokens = measure(reasoning or "")
        content_tokens = measure(content)
        regen = row.get("regen_token_ids") or {}
        if isinstance(regen.get("completion"), list):
            completion = len(regen["completion"])
        else:
            completion = reasoning_tokens + content_tokens + sum(
                measure(json.dumps(arguments, ensure_ascii=False)) for _, arguments in calls
            )
        reasoning_lengths.append(reasoning_tokens)
        content_lengths.append(content_tokens)
        completion_lengths.append(completion)
        if args.max_tokens and measure.unit == "tokens" and completion >= 0.95 * args.max_tokens:
            near_limit += 1
            note("near_max_tokens", rid)

        loop = max(
            repeated_ngram_fraction(reasoning or ""), repeated_ngram_fraction(content)
        )
        if loop > args.loop_threshold:
            loops.append(rid)
            note("repetition_loop", rid)

        if kind == "final_answer" and len(content.strip()) >= 20:
            user = last_user_text(conversations[:-1])
            if len(user.strip()) >= 4:
                user_cjk, answer_cjk = cjk_ratio(user), cjk_ratio(content)
                if (user_cjk >= 0.3 and answer_cjk < 0.05) or (
                    user_cjk < 0.05 and answer_cjk >= 0.3
                ):
                    language.append(rid)
                    note("language_mismatch", rid)

    n = max(len(success), 1)
    report.update(
        {
            "turn_types": dict(types),
            "vs_original_choice": dict(choice),
            "tool_calls": {
                "calls": calls_total,
                "rows_with_invalid_call": rows_with_bad_call,
                "invalid_call_rate": round(rows_with_bad_call / max(types["tool_call"], 1), 4),
                "multi_call_rows": multi_call_rows,
                "problems": dict(call_problems),
            },
            "length_unit": measure.unit,
            "reasoning_length": describe(reasoning_lengths),
            "content_length": describe(content_lengths),
            "completion_length": describe(completion_lengths),
            "near_max_tokens": near_limit,
            "thinking_rows": thinking_rows,
            "empty_reasoning": empty_reasoning,
            "repetition_loop_rate": round(len(loops) / n, 4),
            "language_mismatch_rate": round(len(language) / max(types["final_answer"], 1), 4),
            "examples": examples,
        }
    )
    return report, completion_lengths


def compare_passes(
    by_pass: Dict[str, Dict[str, Dict[str, Any]]]
) -> Dict[str, Dict[str, Any]]:
    """Agreement between every two passes on the prompt ids both produced."""
    result = {}
    for a, b in itertools.combinations(by_pass, 2):
        shared = sorted(set(by_pass[a]) & set(by_pass[b]))
        identical = same_type = both_calls = same_call = 0
        similarity = []
        for rid in shared:
            turn_a = by_pass[a][rid]["conversations"][-1]
            turn_b = by_pass[b][rid]["conversations"][-1]
            identical += turn_signature(turn_a) == turn_signature(turn_b)
            calls_a, calls_b = turn_calls(turn_a), turn_calls(turn_b)
            same_type += bool(calls_a) == bool(calls_b)
            if calls_a and calls_b:
                both_calls += 1
                same_call += calls_a == calls_b
            similarity.append(
                difflib.SequenceMatcher(
                    None, turn_text(turn_a)[:2000], turn_text(turn_b)[:2000]
                ).ratio()
            )
        count = max(len(shared), 1)
        result[f"{a} vs {b}"] = {
            "shared": len(shared),
            "identical_turn": round(identical / count, 4),
            "same_turn_type": round(same_type / count, 4),
            "same_tool_call": round(same_call / max(both_calls, 1), 4),
            "text_similarity_mean": round(sum(similarity) / count, 4),
        }
    return result


def render_prompt_ids(tokenizer, row: Dict[str, Any]) -> int:
    messages = json.loads(json.dumps(row["conversations"][:-1]))
    for message in messages:
        for call in message.get("tool_calls") or []:
            call["function"]["arguments"] = as_json(call["function"].get("arguments")) or {}
    text = tokenizer.apply_chat_template(
        messages,
        tools=as_json(row.get("tools")) or None,
        tokenize=False,
        add_generation_prompt=True,
    )
    return len(tokenizer(text, add_special_tokens=False).input_ids)


def read_hidden_size(path: Optional[str]) -> Optional[int]:
    if not path:
        return None
    try:
        with open(os.path.join(path, "config.json"), encoding="utf-8") as handle:
            config = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    return config.get("hidden_size") or (config.get("text_config") or {}).get("hidden_size")


def storage_report(
    tokenizer,
    successes: Dict[str, List[Dict[str, Any]]],
    completion_lengths: Dict[str, List[int]],
    hidden_size: Optional[int],
) -> Dict[str, Any]:
    prompt_tokens: Dict[str, int] = {}
    for rows in successes.values():
        for index, row in enumerate(rows):
            rid = row_id(row, index)
            if rid not in prompt_tokens:
                prompt_tokens[rid] = render_prompt_ids(tokenizer, row)
    report: Dict[str, Any] = {"prompt_tokens": describe(list(prompt_tokens.values()))}
    total = 0
    for name, rows in successes.items():
        tokens = sum(
            prompt_tokens[row_id(row, i)] + completion_lengths[name][i]
            for i, row in enumerate(rows)
        )
        report[f"{name}_tokens"] = tokens
        total += tokens
    report["total_tokens"] = total
    if hidden_size:
        bytes_total = total * FEATURE_LAYERS * hidden_size * 2
        report["hidden_size"] = hidden_size
        report["feature_storage_gb"] = round(bytes_total / 1e9, 1)
    return report


# ----------------------------------------------------------------------------
# printing


def pct(part: float, whole: float) -> str:
    return f"{100.0 * part / whole:.2f}%" if whole else "-"


def print_pass(name: str, report: Dict[str, Any]) -> None:
    rows = report["rows"]
    print(f"\n=== {name} ===")
    print(
        f"rows {rows}: success {report['success']} ({pct(report['success'], rows)}), "
        f"error {report['error']}, skipped {report['skipped']}"
        + (f", missing prompts {report['missing_prompts']}" if "missing_prompts" in report else "")
    )
    for label in ("error_reasons", "skipped_reasons"):
        for reason, count in report[label]:
            print(f"  {label[:-8]:7s} {count:6d}  {reason}")
    types = report["turn_types"]
    print(f"turn types: {types}")
    if report["vs_original_choice"]:
        print(f"original -> target: {report['vs_original_choice']}")
    calls = report["tool_calls"]
    print(
        f"tool calls: {calls['calls']} calls, invalid rows {calls['rows_with_invalid_call']} "
        f"({100 * calls['invalid_call_rate']:.2f}% of tool_call rows), "
        f"multi-call rows {calls['multi_call_rows']}, problems {calls['problems']}"
    )
    unit = report["length_unit"]
    for label in ("reasoning_length", "content_length", "completion_length"):
        stats = report[label]
        if stats.get("n"):
            print(
                f"{label:18s} ({unit}) mean {stats['mean']} p50 {stats['p50']} "
                f"p90 {stats['p90']} p99 {stats['p99']} max {stats['max']}"
            )
    print(
        f"near --max-tokens {report['near_max_tokens']}, "
        f"empty reasoning {report['empty_reasoning']}/{report['thinking_rows']}, "
        f"repetition loops {100 * report['repetition_loop_rate']:.2f}%, "
        f"language mismatch {100 * report['language_mismatch_rate']:.2f}% of final answers"
    )
    for finding, ids in report["examples"].items():
        print(f"  e.g. {finding}: {', '.join(ids)}")


def warnings_for(reports: Dict[str, Dict[str, Any]], pairs: Dict[str, Dict[str, Any]]) -> List[str]:
    notes = []
    for name, report in reports.items():
        rows = max(report["rows"], 1)
        if (report["error"] + report["skipped"]) / rows > 0.05:
            notes.append(f"{name}: more than 5% of prompts failed or were skipped -- read the reasons")
        if report["tool_calls"]["invalid_call_rate"] > 0.02:
            notes.append(f"{name}: more than 2% of tool-call turns are invalid against the schema")
        if report["tool_calls"]["problems"].get("python_literal"):
            notes.append(
                f"{name}: tool calls with true/false/null render as Python literals; "
                "check token_ids_mismatch or regenerate with --tool-choice none"
            )
        if report["repetition_loop_rate"] > 0.01:
            notes.append(f"{name}: more than 1% of turns look like repetition loops")
        if report["language_mismatch_rate"] > 0.02:
            notes.append(f"{name}: more than 2% of final answers switch language")
        if report["empty_reasoning"]:
            notes.append(f"{name}: thinking rows with empty reasoning")
    for pair, stats in pairs.items():
        if stats["identical_turn"] > 0.8:
            notes.append(f"{pair}: {100 * stats['identical_turn']:.0f}% identical -- the pass adds little")
    return notes


def main() -> int:
    args = parse_args()
    tokenizer = None
    if args.tokenizer_path:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True)
    if args.count_prompt_tokens and tokenizer is None:
        raise SystemExit("--count-prompt-tokens needs --tokenizer-path")
    measure = Measure(tokenizer)

    prompt_ids = None
    if args.prompts:
        prompt_ids = {row_id(row, i) for i, row in enumerate(iter_jsonl(args.prompts))}
        print(f"prompts: {len(prompt_ids)} from {args.prompts}")

    reports: Dict[str, Dict[str, Any]] = {}
    successes: Dict[str, List[Dict[str, Any]]] = {}
    by_pass: Dict[str, Dict[str, Dict[str, Any]]] = {}
    completion_lengths: Dict[str, List[int]] = {}
    for spec in args.passes:
        name, sep, pattern = spec.partition("=")
        if not sep:
            raise SystemExit(f"--pass expects NAME=GLOB, got {spec!r}")
        rows = load_pass(pattern)
        report, completion_lengths[name] = evaluate_pass(
            name, rows, prompt_ids, measure, args
        )
        reports[name] = report
        successes[name] = rows["success"]
        by_pass[name] = {row_id(row, i): row for i, row in enumerate(rows["success"])}
        print_pass(name, report)

    pairs = compare_passes(by_pass) if len(by_pass) > 1 else {}
    if pairs:
        print("\n=== across passes (shared prompt ids) ===")
        for pair, stats in pairs.items():
            print(
                f"{pair}: shared {stats['shared']}, identical {100 * stats['identical_turn']:.1f}%, "
                f"same type {100 * stats['same_turn_type']:.1f}%, "
                f"same tool call {100 * stats['same_tool_call']:.1f}%, "
                f"text similarity {stats['text_similarity_mean']:.3f}"
            )

    storage = None
    if args.count_prompt_tokens:
        hidden_size = args.hidden_size or read_hidden_size(args.tokenizer_path)
        storage = storage_report(tokenizer, successes, completion_lengths, hidden_size)
        print("\n=== feature storage estimate ===")
        stats = storage["prompt_tokens"]
        print(
            f"prompt tokens: mean {stats.get('mean')} p50 {stats.get('p50')} "
            f"p99 {stats.get('p99')} max {stats.get('max')}"
        )
        print(f"total tokens over all passes: {storage['total_tokens']}")
        if "feature_storage_gb" in storage:
            print(
                f"~{storage['feature_storage_gb']} GB at hidden_size {storage['hidden_size']} "
                f"x {FEATURE_LAYERS} layers x bf16, before capture-batch padding"
            )

    notes = warnings_for(reports, pairs)
    print("\n=== notes ===")
    for note in notes or ["nothing above the default thresholds"]:
        print(f"- {note}")

    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(
                {"passes": reports, "across_passes": pairs, "storage": storage, "notes": notes},
                handle,
                ensure_ascii=False,
                indent=2,
            )
        print(f"\nreport -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
