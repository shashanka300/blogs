"""Admit or rewrite a fan-in conclusion by what it claims, not by how many branches returned."""
from dataclasses import dataclass, field
from typing import Literal


@dataclass
class Batch:
    kind: Literal["coverage", "redundancy"]
    items: list[str] = field(default_factory=list)      # the full domain, recorded at fan-out
    returned: set[str] = field(default_factory=set)     # items whose branch came back


@dataclass
class Conclusion:                                        # what the aggregator must fill in (schema / constrained decoding)
    text: str
    quantifier: Literal["existential", "universal"]
    witnesses: list[str] = field(default_factory=list)  # for "found one"


def admit(batch: Batch, c: Conclusion) -> dict:
    if batch.kind == "redundancy":                       # n attempts at one question: nothing can be "missing"
        return {"status": "admitted", "text": c.text}

    residue = [i for i in batch.items if i not in batch.returned]

    if c.quantifier == "existential":
        ok = any(w in batch.returned for w in c.witnesses)
        return {"status": "admitted" if ok else "refused", "text": c.text}

    if not residue:                                      # universal over a fully covered domain
        return {"status": "admitted", "text": c.text}

    covered = len(batch.items) - len(residue)
    return {                                             # universal with gaps: cut it down and name the gap
        "status": "rewritten",
        "text": f"{c.text} (in the {covered} of {len(batch.items)} items examined)",
        "residue": residue,                              # carry this upward, and retry only these
    }


if __name__ == "__main__":
    files = ["src/auth.py", "src/db.py", "src/api.py", "src/util.py",
             "tests/test_auth.py", "tests/test_db.py", "infra/deploy.yaml", "docs/setup.md"]
    batch = Batch("coverage", files, returned=set(files) - {"infra/deploy.yaml"})

    print(admit(batch, Conclusion("Hard-coded credential in src/db.py", "existential", ["src/db.py"])))
    print(admit(batch, Conclusion("No other secrets in the changed files", "universal")))
