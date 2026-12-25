#!/usr/bin/env python3
"""Summarize automatic memory recall composition from jcode event logs.

The report deliberately prints only counts, ids, and short previews. It never
prints stored memory bodies, so it is safe to attach to an issue.

Usage:
    python3 scripts/memory_recall_report.py --days 7
    python3 scripts/memory_recall_report.py --days 7 --json
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import glob
import json
import os
import sys
from pathlib import Path


def jcode_home() -> Path:
    override = os.environ.get("JCODE_HOME")
    return Path(override).expanduser() if override else Path.home() / ".jcode"


def classify(memory_id: str) -> str:
    if memory_id.startswith("skill:") and "::" in memory_id:
        return "skill_part"
    if memory_id.startswith("skill:"):
        return "skill_root"
    if memory_id.startswith("goal:"):
        return "goal"
    if memory_id.startswith("mem_"):
        return "memory"
    return "other"


def load_events(home: Path, days: int) -> list[dict]:
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)
    events: list[dict] = []
    for path in sorted(glob.glob(str(home / "logs" / "memory-events-*.jsonl"))):
        try:
            mtime = dt.datetime.fromtimestamp(Path(path).stat().st_mtime, dt.timezone.utc)
        except OSError:
            continue
        if mtime < cutoff:
            continue
        with open(path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                events.append(event)
    return events


def summarize(events: list[dict]) -> dict:
    counts = collections.Counter(event.get("event", "?") for event in events)
    slot_kinds = collections.Counter()
    item_counts = collections.Counter()
    sessions = set()
    prompts = 0
    prompts_with_memory = 0
    prompt_chars = 0
    discarded = collections.Counter()
    extraction_counts = collections.Counter()
    extraction_runs = 0
    remembered = 0

    for event in events:
        kind = event.get("event")
        detail = event.get("detail") or {}
        if kind == "pending_prepared":
            prompts += 1
            ids = detail.get("memory_ids") or []
            item_counts.update(ids)
            for memory_id in ids:
                slot_kinds[classify(memory_id)] += 1
            if any(classify(memory_id) == "memory" for memory_id in ids):
                prompts_with_memory += 1
            prompt_chars += int(detail.get("prompt_chars") or 0)
            target = detail.get("target_session") or event.get("session_id")
            if target:
                sessions.add(target)
        elif kind == "pending_discarded":
            discarded[str(detail.get("reason") or "unknown")] += 1
        elif kind == "extraction_complete":
            extraction_runs += 1
            extraction_counts[int(detail.get("count") or 0)] += 1
        elif kind == "tool_remembered":
            remembered += 1

    total_slots = sum(slot_kinds.values())
    real_slots = slot_kinds.get("memory", 0)
    skill_slots = slot_kinds.get("skill_root", 0) + slot_kinds.get("skill_part", 0)
    injected = counts.get("memory_injected", 0)
    consumed = counts.get("pending_consumed", 0)
    discard_total = sum(discarded.values())

    def pct(part: int) -> float:
        return round(100.0 * part / total_slots, 1) if total_slots else 0.0

    return {
        "window_days": None,
        "sessions": len(sessions),
        "prompts": prompts,
        "slots": total_slots,
        "slot_kinds": dict(slot_kinds),
        "real_slot_pct": pct(real_slots),
        "skill_slot_pct": pct(skill_slots),
        "prompts_with_real_memory": prompts_with_memory,
        "prompts_with_real_memory_pct": round(100.0 * prompts_with_memory / prompts, 1)
        if prompts
        else 0.0,
        "avg_prompt_chars": round(prompt_chars / prompts, 0) if prompts else 0,
        "injected": injected,
        "consumed": consumed,
        "discarded": discard_total,
        "discard_pct": round(100.0 * discard_total / injected, 1) if injected else 0.0,
        "discard_reasons": dict(discarded),
        "unique_ids": len(item_counts),
        "top_ids": item_counts.most_common(10),
        "extraction_runs": extraction_runs,
        "extraction_nonzero": extraction_runs
        - extraction_counts.get(0, 0),
        "extraction_counts": {str(k): v for k, v in sorted(extraction_counts.items())},
        "tool_remembered": remembered,
        "events": dict(counts),
    }


def print_text(summary: dict) -> None:
    print(f"Recall report, last {summary['window_days']} day(s)")
    print(f"  sessions: {summary['sessions']}")
    print(f"  prompts: {summary['prompts']}  slots: {summary['slots']}")
    kinds = summary["slot_kinds"]
    print(
        "  slots: "
        f"real memory {kinds.get('memory', 0)} ({summary['real_slot_pct']}%), "
        f"skill root {kinds.get('skill_root', 0)}, "
        f"skill part {kinds.get('skill_part', 0)}, "
        f"goal {kinds.get('goal', 0)}, other {kinds.get('other', 0)}"
    )
    print(
        "  prompts with a real memory: "
        f"{summary['prompts_with_real_memory']} ({summary['prompts_with_real_memory_pct']}%)"
    )
    print(f"  average prompt chars: {summary['avg_prompt_chars']}")
    print(
        "  injected: "
        f"{summary['injected']}  consumed: {summary['consumed']}  "
        f"discarded: {summary['discarded']} ({summary['discard_pct']}%)"
    )
    for reason, count in sorted(summary["discard_reasons"].items(), key=lambda kv: -kv[1]):
        print(f"    discarded {reason}: {count}")
    print(f"  unique ids: {summary['unique_ids']}")
    for memory_id, count in summary["top_ids"]:
        print(f"    {count:5d}  {memory_id}")
    print(
        "  extraction: "
        f"{summary['extraction_runs']} run(s), "
        f"{summary['extraction_nonzero']} non-zero"
    )
    print(f"  explicit remembers: {summary['tool_remembered']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--jcode-home", default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    home = Path(args.jcode_home).expanduser() if args.jcode_home else jcode_home()
    events = load_events(home, args.days)
    if not events:
        print(f"No memory events under {home / 'logs'} for the last {args.days} day(s).")
        return 0
    summary = summarize(events)
    summary["window_days"] = args.days
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print_text(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
