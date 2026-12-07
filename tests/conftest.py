import json

import pytest


@pytest.fixture
def jsonl_corpus(tmp_path):
    """Two tiny local 'subsets' as JSONL files: a.jsonl (30 docs), b.jsonl (5 docs)."""

    def write(name, n):
        path = tmp_path / f"{name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for i in range(n):
                f.write(json.dumps({"text": f"{name} document number {i} " * 3, "id": i}) + "\n")
        return str(path)

    return {"a": write("a", 30), "b": write("b", 5)}
