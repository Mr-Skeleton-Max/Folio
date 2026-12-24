"""JSONL records used by the curriculum and benchmark drivers."""
import json


def log(**record):
    print(json.dumps(record), flush=True)
