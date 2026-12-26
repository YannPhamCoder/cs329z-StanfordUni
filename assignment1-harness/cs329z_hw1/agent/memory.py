import json
import re

from pathlib import Path
from cs329z_hw1.tokens import count_tokens


class MemoryStore:

    def __init__(self, memory_dir):

        self.memory_dir = Path(memory_dir)

        self.memory_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.memory_path = (
            self.memory_dir / "memory.json"
        )

    def load(self) -> list[str]:

        if not self.memory_path.exists():
            return []

        content = self.memory_path.read_text(
            encoding="utf-8"
        )

        return json.loads(content)

    def save(self, facts: list[str]) -> None:

        content = json.dumps(
            facts,
            ensure_ascii=False,
            indent=2
        )

        self.memory_path.write_text(
            content,
            encoding="utf-8"
        )

    def remember(self, fact: str) -> str:

        fact = fact.strip()

        if not fact:
            raise ValueError(
                "Cannot remember an empty fact."
            )

        facts = self.load()

        if fact.casefold() in {
            item.casefold()
            for item in facts
        }:
            return f"Already remembered: {fact}"

        facts.append(fact)

        self.save(facts)

        return f"Remembered: {fact}"

    def recall(self, query: str) -> str:

        facts = self.load()

        if not facts:
            return "No memories have been stored yet."

        query_terms = set(
            re.findall(
                r"\w+",
                query.lower()
            )
        )

        scored = []

        for fact in facts:

            fact_terms = set(
                re.findall(
                    r"\w+",
                    fact.lower()
                )
            )

            score = len(
                query_terms & fact_terms
            )

            if score > 0:
                scored.append(
                    (score, fact)
                )

        scored.sort(
            key=lambda item: item[0],
            reverse=True
        )

        matches = [
            fact
            for score, fact in scored[:10]
        ]

        if not matches:
            return (
                "No directly matching memories. "
                "Stored memories:\n"
                + "\n".join(
                    f"- {fact}"
                    for fact in facts[-10:]
                )
            )

        return "\n".join(
            f"- {fact}"
            for fact in matches
        )

    def startup_context(
        self,
        max_tokens: int = 500
    ) -> str:

        facts = self.load()

        selected = []

        for fact in reversed(facts):

            candidate = "\n".join(
                [f"- {fact}"] + selected
            )

            if count_tokens(candidate) > max_tokens:
                continue

            selected.insert(
                0,
                f"- {fact}"
            )

        return "\n".join(selected)