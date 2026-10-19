"""Cut OpenAI-format agent trajectories into prompts for last-turn distillation.

Every assistant turn of a trajectory is a place where the target could be asked
to speak: the turn is either a tool call or a final answer, and the messages
before it (system, user, earlier tool calls, tool responses) are its prompt.
This script writes one row per such cut point, ending on the user or tool
message the target answers next, for

    python scripts/regenerate_train_data.py --regen-last-turn ...

which appends the target's own turn. Train the result on the last turn only
(prepare_hidden_states.py --last-turn-data-path): the earlier assistant turns
were written by whatever produced the trajectory.

Input layout (extract_openai.py output)::

    <input>/<category>/轨迹数据/<session>.json   # a record or a list of records
    record = {"messages": [...], "tools": [...], "assistant_content": "..."}

``assistant_content`` is the final answer; it is only used when ``messages``
stops on a tool response, to tell that the trajectory does end in an answer.

Output: one JSONL file, rows shuffled with --seed::

    {"id", "session_id", "category", "split_type": "tool_call" | "final_answer",
     "split_index", "conversations": [...prompt...], "tools": [...]}

Usage::

    python scripts/build_agent_distill_prompts.py \
        -i /data/agent_traces -o ./cache/dataset/agent_prompts.jsonl \
        --max-per-trajectory 4 --seed 42
"""

import argparse
import hashlib
import json
import os
import random
from collections import Counter
from typing import Any, Dict, Iterator, List, Tuple

# Fields a prompt message keeps. Reasoning of earlier turns is dropped here;
# regenerate_train_data.py would drop it anyway, so it only costs disk.
PROMPT_KEYS = ("role", "content", "tool_calls", "tool_call_id", "name")


def iter_records(fpath: str) -> Iterator[Tuple[str, Dict[str, Any]]]:
    """Yield ``(session_id, record)`` for every usable record of one file."""
    try:
        with open(fpath, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"  skip {fpath}: {exc}")
        return
    records = data if isinstance(data, list) else [data]
    stem = os.path.splitext(os.path.basename(fpath))[0]
    for index, record in enumerate(records, start=1):
        if isinstance(record, dict) and record.get("messages"):
            yield f"{stem}_part{index}", record


def clean_message(message: Dict[str, Any]) -> Dict[str, Any]:
    return {key: message[key] for key in PROMPT_KEYS if message.get(key) is not None}


def cut_points(record: Dict[str, Any]) -> List[Tuple[int, str]]:
    """Return ``(prompt_length, split_type)`` for each place the target speaks."""
    messages = record["messages"]
    points = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        if index == 0 or messages[index - 1].get("role") not in ("user", "tool"):
            continue
        split_type = "tool_call" if message.get("tool_calls") else "final_answer"
        points.append((index, split_type))
    # A trajectory stored without its final turn: the answer lives in
    # assistant_content and the prompt is the whole message list.
    last_role = messages[-1].get("role") if isinstance(messages[-1], dict) else None
    if last_role in ("user", "tool") and str(record.get("assistant_content") or "").strip():
        points.append((len(messages), "final_answer"))
    return points


def build_folder(
    track_dir: str,
    category: str,
    args: argparse.Namespace,
    rng: random.Random,
    seen: set,
    stats: Counter,
) -> List[Dict[str, Any]]:
    rows = []
    for fname in sorted(os.listdir(track_dir)):
        if not fname.endswith(".json"):
            continue
        for session_id, record in iter_records(os.path.join(track_dir, fname)):
            stats["trajectories"] += 1
            points = [
                point
                for point in cut_points(record)
                if args.points == "all" or point[1] == args.points
            ]
            if args.max_per_trajectory and len(points) > args.max_per_trajectory:
                points = sorted(rng.sample(points, args.max_per_trajectory))
            tools = record.get("tools") or []
            for prompt_length, split_type in points:
                prompt = [clean_message(m) for m in record["messages"][:prompt_length]]
                key = json.dumps([prompt, tools], sort_keys=True, ensure_ascii=False)
                digest = hashlib.md5(key.encode("utf-8")).hexdigest()
                if digest in seen:
                    stats["duplicates"] += 1
                    continue
                seen.add(digest)
                rows.append(
                    {
                        "id": f"{category}_{session_id}_{prompt_length}",
                        "session_id": session_id,
                        "category": category,
                        "split_type": split_type,
                        "split_index": prompt_length,
                        "conversations": prompt,
                        "tools": tools,
                    }
                )
    if args.num_samples and len(rows) > args.num_samples:
        rows = rng.sample(rows, args.num_samples)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-i", "--input", required=True, help="extract_openai.py 的输出根目录（含各子文件夹）")
    parser.add_argument("-o", "--output", required=True, help="输出 .jsonl 文件")
    parser.add_argument("--track-subdir", default="轨迹数据", help="每个子文件夹里放轨迹的目录名")
    parser.add_argument(
        "--points",
        choices=["all", "tool_call", "final_answer"],
        default="all",
        help="切哪些位置：全部、只切工具调用前、只切最终回答前",
    )
    parser.add_argument(
        "--max-per-trajectory",
        type=int,
        default=0,
        help="每条轨迹最多保留几个切点（随机抽），0 表示全部保留",
    )
    parser.add_argument("-n", "--num-samples", type=int, default=0, help="每个子文件夹最多保留几条，0 表示不限")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_root = os.path.abspath(args.input)
    rng = random.Random(args.seed)
    seen: set = set()
    all_rows: List[Dict[str, Any]] = []

    folders = sorted(
        d
        for d in os.listdir(input_root)
        if os.path.isdir(os.path.join(input_root, d)) and not d.startswith(".")
    )
    print(f"seed={args.seed} points={args.points} max_per_trajectory={args.max_per_trajectory}")
    print("=" * 60)
    for category in folders:
        track_dir = os.path.join(input_root, category, args.track_subdir)
        if not os.path.isdir(track_dir):
            continue
        stats: Counter = Counter()
        rows = build_folder(track_dir, category, args, rng, seen, stats)
        kinds = Counter(row["split_type"] for row in rows)
        print(
            f"{category}: {stats['trajectories']} 条轨迹 -> {len(rows)} 条 prompt "
            f"(tool_call {kinds['tool_call']}, final_answer {kinds['final_answer']}, "
            f"去重 {stats['duplicates']})"
        )
        all_rows.extend(rows)

    rng.shuffle(all_rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        for row in all_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    kinds = Counter(row["split_type"] for row in all_rows)
    print("=" * 60)
    print(
        f"共 {len(all_rows)} 条 (tool_call {kinds['tool_call']}, "
        f"final_answer {kinds['final_answer']}) -> {args.output}"
    )


if __name__ == "__main__":
    main()
