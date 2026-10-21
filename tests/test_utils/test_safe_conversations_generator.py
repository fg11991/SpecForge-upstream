import json
import tempfile
import unittest
from pathlib import Path

from datasets import Dataset

from specforge.utils import safe_conversations_generator


class SafeConversationsGeneratorTest(unittest.TestCase):
    def test_mixed_optional_tools_keep_consistent_columns_and_preserve_messages(self):
        messages = [{"role": "user", "content": "hello"}]
        tools = [{"type": "function", "function": {"name": "search"}}]
        inputs = [
            {"conversations": messages, "tools": tools},
            {"conversations": messages},
            {"conversations": messages, "tools": None},
            {"conversations": messages, "tools": []},
            {"messages": messages, "tools": json.dumps(tools)},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mixed.jsonl"
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in inputs), encoding="utf-8"
            )
            dataset = Dataset.from_generator(
                safe_conversations_generator,
                gen_kwargs={"file_path": str(path)},
                cache_dir=str(Path(directory) / "arrow"),
            )
            rows = list(dataset)

        self.assertEqual(len(inputs), len(rows))
        for row in rows:
            self.assertEqual({"conversations", "tools"}, set(row))
            self.assertIsInstance(row["tools"], str)
            self.assertEqual(messages, row["conversations"])
        self.assertEqual(
            [tools, [], [], [], tools], [json.loads(row["tools"]) for row in rows]
        )


if __name__ == "__main__":
    unittest.main()
