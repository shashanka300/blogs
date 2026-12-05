"""Block an agent step before it runs if it leads somewhere the agent has already been."""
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


if __name__ == "__main__":
    # A toy travel agent. The tools and the planner are stand-ins for your real ones.
    tools = {
        "search flights SFO to JFK Friday 8am": "8 am SFO-JFK Friday: sold out",
        "open see alternatives": "alternatives page: 8 am SFO-JFK Friday sold out, listed first",
        "search flights SFO to JFK Friday 8:00": "8 am SFO-JFK Friday: sold out",
        "search all flights SFO to JFK Friday": "9:15 am SFO-JFK Friday: 12 seats left",
        "book 9:15 am SFO-JFK Friday": "booked: 9:15 am SFO-JFK Friday, seat 14C",
    }
    # A stuck planner: it keeps proposing its favourite moves, in this order.
    favourites = ["search flights SFO to JFK Friday 8:00", "open see alternatives",
                  "search all flights SFO to JFK Friday"]

    guard = LoopGuard()
    for action in ["search flights SFO to JFK Friday 8am", "open see alternatives"]:
        guard.record(action, tools[action])
        print(f"RAN      {action:40} -> {tools[action]}")

    for action in favourites:           # the planner's next proposals, one at a time
        ok, why = guard.check(action)
        if not ok:
            print(f"BLOCKED  {action:40} {why}")
            continue
        guard.record(action, tools[action])
        print(f"RAN      {action:40} -> {tools[action]}")
        break

    action = "book 9:15 am SFO-JFK Friday"
    guard.record(action, tools[action])
    print(f"RAN      {action:40} -> {tools[action]}")
