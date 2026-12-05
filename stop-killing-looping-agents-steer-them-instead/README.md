# Stop killing looping agents. Steer them instead.

*Dec 5, 2026 · Shashanka*

You ask a travel agent bot to book the 8 am flight from San Francisco to New York on Friday. It searches. The flight is sold out. It opens "see alternatives", which shows the same sold-out flight at the top. So it searches for the 8 am flight again. Sold out. Alternatives. Search again.

Twenty minutes and 50 steps later, it hits the step cap and stops with "I wasn't able to complete your booking." There were seats on a 9:15 flight the whole time. The agent never looked, because every turn it walked back into a place it had already been.

Anyone who has run agents in production has seen some version of this. Agents get stuck in loops all the time, and the way we deal with it is a bit like stopping a car by letting it run out of fuel.

## What we do about loops today

The usual defences, roughly in order of how often I see them:

- **Step caps and token budgets.** Stop after 50 steps or $2 of tokens. It limits the damage, but the run still fails.
- **Repeat detectors.** Count identical tool calls or identical results. After 3 in a row, abort or escalate. Libraries such as [sgr-agent](https://docs.rs/crate/sgr-agent/0.7.6/source/src/loop_detect.rs) add a softer warning tier before the abort.
- **Nudges.** When a repeat is spotted, add a line to the prompt like "you seem to be repeating yourself, try something else." Sometimes the model listens.
- **Handing off.** A recent paper, [LoopRoute](https://arxiv.org/abs/2611.25363), notices a repeated state and action and briefly hands control to a stronger model before handing it back.

All four share a blind spot. They wait for the loop to happen, at least once and often three times, before they act. And they key on exact repeats. The travel bot never made the exact same call three times in a row. It alternated between two pages, with slightly different wording each time. A counter looking for three identical calls never fired.

## Look where you're going, not where you've been

A loop is not really about repeated *actions*. It is about returning to a *situation* you have already been in. The travel bot's actions varied a little. The situation it kept landing in, "looking at a sold-out 8 am flight", never changed.

So flip the check around. Before each step runs:

1. **Guess where the step leads.** Write down, in a short description, the situation you expect to be in afterwards.
2. **Compare that guess with everywhere you've already been.** Use a similarity score, not an exact match, so slightly reworded repeats still count.
3. **If it's a place you've been, don't take the step.** Block that move, and tell the planner plainly that this destination is a dead end, so it stops proposing it.
4. **Let the planner pick something else.** It now has to choose a step that leads somewhere new.

The difference from today's tools is timing and target. The check runs *before* the step, not after three repeats. It compares *where you end up*, not which tool you called. And the response is "go somewhere else", not "stop".

## How to build it: a small guard between the planner and the tools

The guard sits where your agent loop already passes a proposed step from the planner to the tool runner. It needs four things:

1. **A record of where you've been.** After every step, store a short description of what actually happened, for example "8 am SFO-JFK Friday: sold out". Keep the last few hundred.
2. **A guess of where a step leads.** The simplest version: if a near-identical step ran before, assume it leads to the same place. For something smarter, use a small model trained on your own logs of step and result, or a dry run for tools that support one.
3. **A similarity check.** Compare the guess against every place in the record. Text similarity works for a start. An embedding and cosine similarity work better. Count it as the same place above a threshold. 0.85 is a reasonable start.
4. **A dead-end note for the planner.** When a step is blocked, add a line to the planner's prompt naming the destination as a dead end. Let it expire after about 8 steps, so a page that might have changed can be tried again later.

```mermaid
flowchart LR
    P["Planner proposes a step<br/>reads the dead-end notes"] --> G["Guess where it leads<br/>from similar past steps"]
    G --> D{"Been there?"}
    D -- "yes" --> B["Block the step<br/>mark it a dead end"]
    B -- "pick another" --> P
    D -- "no" --> R["Run the step<br/>record where it led"]
    R -- "next step" --> P
```

Every proposed step is checked before it runs. A step that leads back to a known place is blocked, and the planner picks again.

Here it is in plain Python, using only the standard library ([`loop_guard.py`](./loop_guard.py) in this folder, with the demo below):

```python
from difflib import SequenceMatcher


def similar(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


class LoopGuard:
    def __init__(self, threshold: float = 0.85, block_for: int = 8):
        self.threshold = threshold      # how close two situations must be to count as "the same place"
        self.block_for = block_for      # steps a dead end stays blocked before it may be tried again
        self.visited: list[str] = []    # situations the agent has actually been in
        self.history: list[tuple[str, str]] = []   # (action, what it led to)
        self.blocked: dict[str, int] = {}          # dead end -> step at which it unblocks
        self.step = 0

    def predict(self, action: str) -> str | None:
        """Guess where an action leads: reuse what the most similar past action led to.
        Swap in a small model or a dry run for anything smarter."""
        best = max(self.history, key=lambda h: similar(action, h[0]), default=None)
        if best and similar(action, best[0]) >= 0.9:
            return best[1]
        return None                     # no idea yet, so treat it as somewhere new

    def check(self, action: str) -> tuple[bool, str]:
        """Call BEFORE running the action."""
        guess = self.predict(action)
        if guess is None:
            return True, "new territory"
        for seen in self.visited:
            score = similar(guess, seen)
            if score >= self.threshold:
                self.blocked[seen] = self.step + self.block_for
                return False, f"leads back to '{seen}' (similarity {score:.2f})"
        return True, "new territory"

    def record(self, action: str, observed: str) -> None:
        """Call AFTER the action runs, with what actually happened."""
        self.history.append((action, observed))
        self.visited.append(observed)
        self.step += 1
        self.blocked = {s: t for s, t in self.blocked.items() if t > self.step}

    def planner_note(self) -> str:
        """Add this to the planner's prompt so it stops proposing dead ends."""
        return "\n".join(f"DEAD END, do not go back to: {s}" for s in self.blocked)
```

In your loop, call `guard.check(step)` before running a step and `guard.record(step, result)` after. Each time you call the planner, add `guard.planner_note()` to its prompt. That is the whole integration.

## The travel bot, run again

Same request, same stubborn planner, with the guard in place. The planner's favourite moves, in order, are the 8 am search (reworded as "8:00"), the alternatives page, and only then a search across all Friday flights.

```text
RAN      search flights SFO to JFK Friday 8am     -> 8 am SFO-JFK Friday: sold out
RAN      open see alternatives                    -> alternatives page: 8 am SFO-JFK Friday sold out, listed first
BLOCKED  search flights SFO to JFK Friday 8:00    leads back to '8 am SFO-JFK Friday: sold out' (similarity 1.00)
BLOCKED  open see alternatives                    leads back to 'alternatives page: 8 am SFO-JFK Friday sold out, listed first' (similarity 1.00)
RAN      search all flights SFO to JFK Friday     -> 9:15 am SFO-JFK Friday: 12 seats left
RAN      book 9:15 am SFO-JFK Friday              -> booked: 9:15 am SFO-JFK Friday, seat 14C
```

That is the real output of `python loop_guard.py`. Four tool calls instead of 50. The reworded search never ran, because the guard recognised where it would land even though the wording changed. A counter of identical calls would have let it through.

Notice what the guard did not do. It did not stop the run, and it did not ask a bigger model for help. It closed two doors, and the planner walked through the one that was left.

## What you can do today, without the full guard

1. **Log outcomes, not just calls.** Write down a one-line summary of what each step returned. Loops show up in the results long before they show up in the call list.
2. **Compare by meaning, not by string.** Swap your "3 identical calls" check for a similarity check on those result summaries. It catches the reworded repeats an exact match misses.
3. **Tell the planner what didn't work.** Even without blocking anything, a short "already tried, led to X" list in the prompt cuts a lot of loops on its own.

## Limits, and when not to use it

- **Some revisits are legitimate.** Polling a job until it finishes, or re-reading a file after editing it, returns to the same place on purpose. Exclude those tools, or let the change you just made count as a new place.
- **The guess can be wrong.** A crude predictor will sometimes block a step that would have led somewhere new. Keep the block short (8 steps here) so a wrong guess costs little, and log every block so you can tune the threshold.
- **All doors can close.** If every option the planner has leads somewhere it's been, step back to the last point where there was an untried choice. Only then escalate to a person. That's still better than burning the step budget first.

## The short version

Don't wait for an agent to loop three times and then kill it. Before each step, ask where it leads. If the answer is "somewhere we've already been", close that door and let the planner pick another.

---

**How do you handle loops in your agents today?** Step caps, repeat counters, something cleverer? I'd like to hear what has worked and what hasn't. Reply in the comments, or open an issue on the [code for this post](https://github.com/shashanka300/blogs/tree/main/stop-killing-looping-agents-steer-them-instead).
