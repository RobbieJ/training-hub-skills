#!/usr/bin/env python3
"""
Validate JSONL training data for training-hub compatibility.

Usage:
    python validate_dataset.py <path_to_jsonl>
    python validate_dataset.py data.jsonl --verbose
    python validate_dataset.py data.jsonl --sample 100
"""

import json
import sys
import argparse
from pathlib import Path
from collections import Counter


VALID_ROLES = {"system", "user", "assistant", "pretraining"}


def validate_message(msg: dict, line_num: int) -> list[str]:
    """Validate a single message object."""
    errors = []

    if not isinstance(msg, dict):
        errors.append(f"Line {line_num}: Message is not a dict: {type(msg)}")
        return errors

    if "role" not in msg:
        errors.append(f"Line {line_num}: Message missing 'role' field")
    elif msg["role"] not in VALID_ROLES:
        errors.append(f"Line {line_num}: Invalid role '{msg['role']}'. Valid: {VALID_ROLES}")

    if "content" not in msg:
        errors.append(f"Line {line_num}: Message missing 'content' field")
    elif not isinstance(msg["content"], str):
        errors.append(f"Line {line_num}: 'content' must be string, got {type(msg['content'])}")
    elif len(msg["content"].strip()) == 0:
        errors.append(f"Line {line_num}: Empty content in {msg.get('role', 'unknown')} message")

    return errors


def validate_record(record: dict, line_num: int) -> list[str]:
    """Validate a single JSONL record."""
    errors = []

    if not isinstance(record, dict):
        errors.append(f"Line {line_num}: Record is not a dict")
        return errors

    if "messages" not in record:
        errors.append(f"Line {line_num}: Missing 'messages' field")
        return errors

    messages = record["messages"]
    if not isinstance(messages, list):
        errors.append(f"Line {line_num}: 'messages' must be a list")
        return errors

    if len(messages) == 0:
        errors.append(f"Line {line_num}: Empty messages list")
        return errors

    # Validate each message
    for i, msg in enumerate(messages):
        errors.extend(validate_message(msg, line_num))

    # Check for at least one assistant message (for training)
    roles = [m.get("role") for m in messages if isinstance(m, dict)]
    if "assistant" not in roles and "pretraining" not in roles:
        errors.append(f"Line {line_num}: No 'assistant' or 'pretraining' message found")

    return errors


def validate_jsonl(filepath: Path, verbose: bool = False, sample: int | None = None) -> dict:
    """Validate entire JSONL file."""
    stats = {
        "total_lines": 0,
        "valid_records": 0,
        "invalid_records": 0,
        "errors": [],
        "role_counts": Counter(),
        "avg_messages_per_record": 0,
        "total_messages": 0,
    }

    with open(filepath, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            if sample and line_num > sample:
                break

            stats["total_lines"] += 1
            line = line.strip()

            if not line:
                continue

            # Parse JSON
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                stats["invalid_records"] += 1
                stats["errors"].append(f"Line {line_num}: Invalid JSON - {e}")
                continue

            # Validate record
            errors = validate_record(record, line_num)

            if errors:
                stats["invalid_records"] += 1
                stats["errors"].extend(errors)
            else:
                stats["valid_records"] += 1
                # Count roles
                if "messages" in record:
                    for msg in record["messages"]:
                        if isinstance(msg, dict) and "role" in msg:
                            stats["role_counts"][msg["role"]] += 1
                            stats["total_messages"] += 1

    if stats["valid_records"] > 0:
        stats["avg_messages_per_record"] = stats["total_messages"] / stats["valid_records"]

    return stats


def main():
    parser = argparse.ArgumentParser(description="Validate JSONL training data for training-hub")
    parser.add_argument("filepath", type=Path, help="Path to JSONL file")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show all errors")
    parser.add_argument("--sample", "-s", type=int, help="Only validate first N lines")
    args = parser.parse_args()

    if not args.filepath.exists():
        print(f"Error: File not found: {args.filepath}")
        sys.exit(1)

    print(f"Validating: {args.filepath}")
    if args.sample:
        print(f"Sampling first {args.sample} lines")
    print()

    stats = validate_jsonl(args.filepath, args.verbose, args.sample)

    # Print results
    print("=" * 50)
    print("VALIDATION RESULTS")
    print("=" * 50)
    print(f"Total lines:     {stats['total_lines']}")
    print(f"Valid records:   {stats['valid_records']}")
    print(f"Invalid records: {stats['invalid_records']}")
    print()

    if stats["valid_records"] > 0:
        print("Message statistics:")
        print(f"  Total messages: {stats['total_messages']}")
        print(f"  Avg per record: {stats['avg_messages_per_record']:.1f}")
        print("  Role distribution:")
        for role, count in sorted(stats["role_counts"].items()):
            print(f"    {role}: {count}")
        print()

    if stats["errors"]:
        print(f"ERRORS ({len(stats['errors'])} total):")
        errors_to_show = stats["errors"] if args.verbose else stats["errors"][:10]
        for error in errors_to_show:
            print(f"  - {error}")
        if not args.verbose and len(stats["errors"]) > 10:
            print(f"  ... and {len(stats['errors']) - 10} more (use --verbose to see all)")
        print()

    # Exit code
    if stats["invalid_records"] > 0:
        print("FAILED: Dataset has validation errors")
        sys.exit(1)
    else:
        print("PASSED: Dataset is valid for training-hub")
        sys.exit(0)


if __name__ == "__main__":
    main()
