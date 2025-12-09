# Data Formats

Training Hub uses JSONL (JSON Lines) format exclusively. Each line contains one complete JSON object.

## Message Format

```json
{"messages": [
  {"role": "system", "content": "You are a helpful assistant."},
  {"role": "user", "content": "What is machine learning?"},
  {"role": "assistant", "content": "Machine learning is..."}
]}
```

### Message Roles

| Role | Purpose | Loss Calculation |
|------|---------|------------------|
| `system` | Context/instructions | Never included |
| `user` | User input | Not included (default) |
| `assistant` | Model response | Included (default) |
| `pretraining` | Raw text for continued pretraining | Included |

### Optional Fields

**reasoning_content** - Chain-of-thought reasoning in assistant messages:
```json
{"messages": [
  {"role": "user", "content": "What is 25 * 4?"},
  {"role": "assistant", "content": "100", "reasoning_content": "25 * 4 = 100"}
]}
```

**unmask** - Include all content in loss calculation:
```json
{"messages": [
  {"role": "user", "content": "Question", "unmask": true},
  {"role": "assistant", "content": "Answer"}
]}
```

## Multi-Turn Conversations

```json
{"messages": [
  {"role": "system", "content": "You are a coding assistant."},
  {"role": "user", "content": "Write a Python hello world"},
  {"role": "assistant", "content": "print('Hello, World!')"},
  {"role": "user", "content": "Now make it say goodbye"},
  {"role": "assistant", "content": "print('Goodbye, World!')"}
]}
```

## Converting from Other Formats

### From CSV

```python
import csv
import json

def csv_to_jsonl(csv_path, jsonl_path, question_col, answer_col, system_prompt=None):
    with open(csv_path) as f_in, open(jsonl_path, 'w') as f_out:
        reader = csv.DictReader(f_in)
        for row in reader:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": row[question_col]})
            messages.append({"role": "assistant", "content": row[answer_col]})
            f_out.write(json.dumps({"messages": messages}) + '\n')
```

### From HuggingFace Datasets

```python
from datasets import load_dataset
import json

def hf_to_jsonl(dataset_name, output_path, input_field, output_field):
    dataset = load_dataset(dataset_name, split="train")
    with open(output_path, 'w') as f:
        for item in dataset:
            record = {"messages": [
                {"role": "user", "content": item[input_field]},
                {"role": "assistant", "content": item[output_field]}
            ]}
            f.write(json.dumps(record) + '\n')
```

### From Alpaca Format

```python
import json

def alpaca_to_jsonl(alpaca_path, jsonl_path):
    with open(alpaca_path) as f:
        data = json.load(f)

    with open(jsonl_path, 'w') as f:
        for item in data:
            user_content = item['instruction']
            if item.get('input'):
                user_content += f"\n\nInput: {item['input']}"
            record = {"messages": [
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": item['output']}
            ]}
            f.write(json.dumps(record) + '\n')
```

## Pre-Processed Format

For OSFT with `use_processed_dataset=True`:

```json
{"input_ids": [1, 2345, 6789, ...], "labels": [-100, -100, 6789, ...]}
```

Labels use `-100` for tokens excluded from loss calculation.

## Validation

Always validate before training:

```bash
python scripts/validate_dataset.py ./training_data.jsonl
```

This checks:
- Valid JSONL format (one JSON object per line)
- Required `messages` field present
- Valid roles: system, user, assistant, pretraining
- Non-empty content fields
- Proper message structure
