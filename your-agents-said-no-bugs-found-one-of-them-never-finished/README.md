# Your agents said "no bugs found". One of them never finished.

*Dec 5, 2026 · Shashanka*

A pull request touches 8 files. You fan out 8 agents, one per file, to look for leaked secrets. Each gets 80 seconds.

Seven come back. One finds a database password on line 212 of `src/db.py`. The eighth, reading a 4,100-line generated deployment manifest, times out.

The summary that lands in your review says: "One hard-coded credential in `src/db.py`. No other secrets present."

The second sentence is the problem. Nobody looked at the deployment manifest, which is one of the likeliest places in the whole diff for a secret to sit. When someone finally does, there is a base64 token in it. It shipped, because an 80-second timeout quietly decided whether a security conclusion was true.

This is not a corner case. Agent-based code review, secret scanning, compliance checks and data-quality audits all work the same way: split the job across agents, then merge the results into one verdict. And the verdict people pay for is almost always a negative one: nothing leaked, nothing failed, nothing is broken. That is exactly the kind of answer a single missing branch can make false.

## Why this keeps happening

Every orchestrator I know decides whether partial results are good enough by counting. Wait for all. Take the first N. Take a quorum. Time out and pass along whatever came back, maybe with a note saying "1 branch failed."

That habit comes from scatter-gather RPC, where you fire the same request at several servers and take the fastest good answer. Any one answer is as good as another, so counting works.

Agent fan-out is often different. Each branch covers a different piece of the job, and the answer you want is frequently a negative: no secrets, no failing controls, no bad rows, no vulnerable dependencies. A count tells you how many branches returned. It says nothing about whether the conclusion still holds with one missing.

Asking the model to add a caveat does not fix it either. In practice the note gets lost in the summary, and the clean bill of health is what people read.

## Judge the answer by what it claims, not by how many came back

There are two kinds of conclusion, and a missing branch affects them in opposite ways.

| The answer says | Example | A branch is missing. Is the answer still true? |
| --- | --- | --- |
| "I found one" | "There is a hard-coded credential in `src/db.py`" | Yes. The file that returned is still a witness. Nothing the missing branch could say takes it away. |
| "There are none" | "No other secrets in the changed files" | No. The missing branch is exactly where a counterexample could be. |

Logicians call these an existential claim and a universal claim. The rule is old and simple: you cannot prove "there are none" from an incomplete survey.

So the fix is to stop asking "did enough branches return?" and start asking "what kind of claim is this, and over which items?" A "found one" answer is admitted no matter what is missing. A "there are none" answer is admitted only if every item was examined. Otherwise it is cut down to the items that were, and the unexamined ones are named.

The same orchestrator can still use majority vote when the branches are redundant, like five agents rating the severity of one log line. There is no list of items there, so nothing can be missing.

## How to build it: four small pieces of plain code

None of this needs a smarter model. The model only has to fill in a couple of labelled fields. Everything else is ordinary, deterministic code, which is why you can trust it where you cannot trust the model's own caveats.

1. **Tag the batch when you fan out.** At the point where the orchestrator loops over items, record whether this is a *coverage* batch (each branch covers a different item) or a *redundancy* batch (each branch answers the same question). For coverage, store the full list of items, for example the 8 changed file paths.
2. **Make the aggregator say what kind of claim it is making.** Call the summarising model with a schema it must fill: the claim text, a `quantifier` field set to `existential` or `universal`, and either the witnesses (for "found one") or the domain it is claiming over (for "there are none"). Constrained decoding makes these fields reliable.
3. **Check, then admit or rewrite.** An `existential` claim is admitted if its witnesses are among the items that returned. A `universal` claim is admitted only if the unexamined list, the *residue*, is empty. If it is not, the claim is rewritten to cover only what was checked, with the counts and the residue attached: "No other secrets in the 7 of 8 files examined. Not examined: `infra/deploy.yaml`."
4. **Carry the gap upward.** If this result feeds a larger join, the residue goes with it. A parent summary cannot turn "7 of 8" back into "all" by accident. As a bonus, you now know exactly which one item to retry, instead of re-running the whole batch with longer timeouts.

```mermaid
flowchart LR
    A["Fan out<br/>tag the batch, list the items"] --> B["Branches run<br/>some may time out"]
    B --> C["Aggregator fills fields<br/>claim, quantifier, domain"]
    C --> D{"Claim type?"}
    D -- "found one" --> E["Admit the claim<br/>no caveat needed"]
    D -- "there are none" --> F{"Every item<br/>checked?"}
    F -- "yes" --> E
    F -- "no" --> G["Cut to checked items<br/>name the gap, retry only it"]
```

A "found one" answer goes straight through. A "there are none" answer passes only when nothing is missing. Otherwise it is cut down and the gap is named.

Here is the whole check in plain Python ([`fanin_check.py`](./fanin_check.py) in this folder). It runs as is, and it drops into any orchestrator that lets you see what was dispatched and what came back.

```python
from dataclasses import dataclass, field
from typing import Literal


@dataclass
class Batch:
    kind: Literal["coverage", "redundancy"]
    items: list[str] = field(default_factory=list)      # the full domain, recorded at fan-out
    returned: set[str] = field(default_factory=set)     # items whose branch came back


@dataclass
class Conclusion:                                        # what the aggregator must fill in
    text: str
    quantifier: Literal["existential", "universal"]
    witnesses: list[str] = field(default_factory=list)  # for "found one"


def admit(batch: Batch, c: Conclusion) -> dict:
    if batch.kind == "redundancy":                       # n attempts at one question: nothing can be missing
        return {"status": "admitted", "text": c.text}

    residue = [i for i in batch.items if i not in batch.returned]

    if c.quantifier == "existential":
        ok = any(w in batch.returned for w in c.witnesses)
        return {"status": "admitted" if ok else "refused", "text": c.text}

    if not residue:                                      # "none" over a fully covered domain
        return {"status": "admitted", "text": c.text}

    covered = len(batch.items) - len(residue)
    return {                                             # "none" with gaps: cut it down, name the gap
        "status": "rewritten",
        "text": f"{c.text} (in the {covered} of {len(batch.items)} items examined)",
        "residue": residue,                              # carry upward, retry only these
    }


files = ["src/auth.py", "src/db.py", "src/api.py", "src/util.py",
         "tests/test_auth.py", "tests/test_db.py", "infra/deploy.yaml", "docs/setup.md"]
batch = Batch("coverage", files, returned=set(files) - {"infra/deploy.yaml"})

print(admit(batch, Conclusion("Hard-coded credential in src/db.py", "existential", ["src/db.py"])))
# {'status': 'admitted', 'text': 'Hard-coded credential in src/db.py'}

print(admit(batch, Conclusion("No other secrets in the changed files", "universal")))
# {'status': 'rewritten', 'text': 'No other secrets in the changed files (in the 7 of 8 items examined)',
#  'residue': ['infra/deploy.yaml']}
```

The `Conclusion` fields are what you ask the summarising model to return. With OpenAI, Anthropic or vLLM that is a JSON schema or structured output, so the `quantifier` field always comes back as one of the two values.

## The same PR, run again

Back to the 8-file pull request, with the four pieces in place.

| Step | What happens |
| --- | --- |
| Fan out | Batch tagged `coverage`, domain = the 8 changed files. 8 agents, 80 s each. |
| Branches return | 7 return in 31 to 68 s. `infra/deploy.yaml` times out. Residue = 1 file. |
| The finding | "Hard-coded credential in `src/db.py`", `existential`. Witness returned, so it is admitted with no caveat. |
| The all-clear | "No other secrets", `universal`. Residue is not empty, so it is refused and rewritten to "No other secrets in the 7 of 8 files examined. Not examined: `infra/deploy.yaml`." |
| Retry | Only the residue file is re-sent, with a 240 s timeout and chunked reading. It returns in 154 s with a base64 token. |
| Final | Residue is empty. The universal is now allowed: two secrets found, none elsewhere. |

Under a count-based timeout, the review would have said "no other secrets present" and the deployment token would have shipped. Here, the worst case is an honest "7 of 8" with the missing file named, and one cheap retry closes the gap.

Notice which file timed out. It is usually the big, generated, awkward one, and those are exactly where findings tend to hide. Timeouts do not fail at random.

## What you can do today, without rewriting anything

If you can't change your orchestrator this week, three habits get you most of the way:

1. **Log what each branch covered.** Store the list of items at fan-out and the list that came back. One line of logging turns "did we check everything?" from a guess into a lookup.
2. **Never let a failed branch count as clean.** A timeout, an error or an empty reply means "unknown", not "nothing found". Make your summary say so, by item name.
3. **Retry only what's missing.** When an item drops out, resend that one item with a longer timeout or a smaller chunk. It is far cheaper than raising every timeout or re-running the whole batch.

## Where it matters, and where it doesn't

It matters most anywhere the product you sell is a negative: code review, secret and dependency scanning, compliance and control testing, data-quality audits, log triage. A false "all clear" in those is the expensive kind of wrong.

Some honest limits:

- **It needs a real list of items.** If the domain came from a search ("all files mentioning `password`"), the list itself may be incomplete. Record whether the domain is closed (from a diff, a manifest, a table) or open (from a search), and treat open ones with care.
- **The model can mislabel its claim.** Constrained decoding helps, but a sloppy prompt can still mark "none found" as existential. A simple check on the claim text catches most of it.
- **It does not make the branches smarter.** A branch that returns but reads its file badly still counts as covered. This guards against the gaps you can see, not the ones you can't.

Research is starting to name the same problem. [When Absence Is Evidence](https://www.alphaxiv.org/abs/2608.04591) (2026) shows models routinely claim a confident negative from incomplete data. The fix there is in the model's reasoning. The fix here is in the join, which you control today.

The one-line version: a missing branch can never weaken "I found one", and "there are none" can never survive one.

---

**How does your orchestrator handle a branch that never comes back?** Wait for all, take a quorum, or pass along a "1 failed" note? I'd like to hear what you've seen go wrong. Reply in the comments, or open an issue on the [code for this post](https://github.com/shashanka300/blogs).

*Shashanka builds agentic AI systems and writes about the small design choices that decide whether agents can be trusted. More posts at [github.com/shashanka300/blogs](https://github.com/shashanka300/blogs).*
