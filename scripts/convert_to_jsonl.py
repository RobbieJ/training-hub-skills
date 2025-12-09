#!/usr/bin/env python3
"""
Convert various data formats to training-hub JSONL format.

Supported formats:
- CSV (with configurable columns)
- Alpaca JSON (instruction/input/output)
- ShareGPT JSON (conversations array)
- HuggingFace datasets

Usage:
    python convert_to_jsonl.py csv input.csv output.jsonl --question-col question --answer-col answer
    python convert_to_jsonl.py alpaca input.json output.jsonl
    python convert_to_jsonl.py sharegpt input.json output.jsonl
    python convert_to_jsonl.py huggingface dataset_name output.jsonl --input-field instruction --output-field response
"""

import json
import csv
import argparse
from pathlib import Path


def convert_csv(
    input_path: Path,
    output_path: Path,
    question_col: str,
    answer_col: str,
    system_col: str | None = None,
    system_prompt: str | None = None,
) -> int:
    """Convert CSV to JSONL format."""
    count = 0
    with open(input_path, "r", encoding="utf-8") as f_in, open(output_path, "w", encoding="utf-8") as f_out:
        reader = csv.DictReader(f_in)

        for row in reader:
            messages = []

            # Add system message
            if system_col and system_col in row and row[system_col]:
                messages.append({"role": "system", "content": row[system_col]})
            elif system_prompt:
                messages.append({"role": "system", "content": system_prompt})

            # Add user/assistant messages
            if question_col not in row or answer_col not in row:
                continue

            messages.append({"role": "user", "content": row[question_col]})
            messages.append({"role": "assistant", "content": row[answer_col]})

            f_out.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
            count += 1

    return count


def convert_alpaca(input_path: Path, output_path: Path, system_prompt: str | None = None) -> int:
    """Convert Alpaca format to JSONL."""
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    count = 0
    with open(output_path, "w", encoding="utf-8") as f_out:
        for item in data:
            messages = []

            # Add system message
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})

            # Build user message
            user_content = item.get("instruction", "")
            if item.get("input"):
                user_content += f"\n\nInput: {item['input']}"

            messages.append({"role": "user", "content": user_content})
            messages.append({"role": "assistant", "content": item.get("output", "")})

            f_out.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
            count += 1

    return count


def convert_sharegpt(input_path: Path, output_path: Path) -> int:
    """Convert ShareGPT format to JSONL."""
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    count = 0
    with open(output_path, "w", encoding="utf-8") as f_out:
        for item in data:
            conversations = item.get("conversations", [])
            if not conversations:
                continue

            messages = []
            for conv in conversations:
                # Map ShareGPT roles to training-hub roles
                role = conv.get("from", "").lower()
                if role == "human":
                    role = "user"
                elif role == "gpt":
                    role = "assistant"

                if role in ("user", "assistant", "system"):
                    messages.append({"role": role, "content": conv.get("value", "")})

            if messages:
                f_out.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
                count += 1

    return count


def convert_huggingface(
    dataset_name: str,
    output_path: Path,
    input_field: str,
    output_field: str,
    split: str = "train",
    system_prompt: str | None = None,
) -> int:
    """Convert HuggingFace dataset to JSONL."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("Error: datasets library not installed. Run: pip install datasets")
        return 0

    dataset = load_dataset(dataset_name, split=split)

    count = 0
    with open(output_path, "w", encoding="utf-8") as f_out:
        for item in dataset:
            messages = []

            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})

            messages.append({"role": "user", "content": str(item.get(input_field, ""))})
            messages.append({"role": "assistant", "content": str(item.get(output_field, ""))})

            f_out.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
            count += 1

    return count


def main():
    parser = argparse.ArgumentParser(description="Convert data formats to training-hub JSONL")
    subparsers = parser.add_subparsers(dest="format", required=True)

    # CSV parser
    csv_parser = subparsers.add_parser("csv", help="Convert CSV file")
    csv_parser.add_argument("input", type=Path, help="Input CSV file")
    csv_parser.add_argument("output", type=Path, help="Output JSONL file")
    csv_parser.add_argument("--question-col", "-q", required=True, help="Question/input column name")
    csv_parser.add_argument("--answer-col", "-a", required=True, help="Answer/output column name")
    csv_parser.add_argument("--system-col", "-s", help="System prompt column name")
    csv_parser.add_argument("--system-prompt", help="Static system prompt for all records")

    # Alpaca parser
    alpaca_parser = subparsers.add_parser("alpaca", help="Convert Alpaca JSON format")
    alpaca_parser.add_argument("input", type=Path, help="Input JSON file")
    alpaca_parser.add_argument("output", type=Path, help="Output JSONL file")
    alpaca_parser.add_argument("--system-prompt", help="System prompt for all records")

    # ShareGPT parser
    sharegpt_parser = subparsers.add_parser("sharegpt", help="Convert ShareGPT JSON format")
    sharegpt_parser.add_argument("input", type=Path, help="Input JSON file")
    sharegpt_parser.add_argument("output", type=Path, help="Output JSONL file")

    # HuggingFace parser
    hf_parser = subparsers.add_parser("huggingface", help="Convert HuggingFace dataset")
    hf_parser.add_argument("dataset", help="HuggingFace dataset name")
    hf_parser.add_argument("output", type=Path, help="Output JSONL file")
    hf_parser.add_argument("--input-field", "-i", required=True, help="Input field name")
    hf_parser.add_argument("--output-field", "-o", required=True, help="Output field name")
    hf_parser.add_argument("--split", default="train", help="Dataset split (default: train)")
    hf_parser.add_argument("--system-prompt", help="System prompt for all records")

    args = parser.parse_args()

    if args.format == "csv":
        count = convert_csv(
            args.input,
            args.output,
            args.question_col,
            args.answer_col,
            args.system_col,
            args.system_prompt,
        )
    elif args.format == "alpaca":
        count = convert_alpaca(args.input, args.output, args.system_prompt)
    elif args.format == "sharegpt":
        count = convert_sharegpt(args.input, args.output)
    elif args.format == "huggingface":
        count = convert_huggingface(
            args.dataset,
            args.output,
            args.input_field,
            args.output_field,
            args.split,
            args.system_prompt,
        )

    print(f"Converted {count} records to {args.output}")


if __name__ == "__main__":
    main()
