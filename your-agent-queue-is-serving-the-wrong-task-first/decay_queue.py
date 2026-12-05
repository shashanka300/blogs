"""Order paused agent tasks by how fast their finished work is going bad, not by how long they waited."""
from dataclasses import dataclass, field


@dataclass
class Piece:                          # one piece of finished work a paused task is holding
    name: str
    redo_cost: float                  # dollars to rebuild it from scratch
    half_life_s: float                # seconds until half of its value is gone
    age_s: float = 0.0                # seconds since it was produced

    def spoiled(self, extra_s: float = 0.0) -> float:
        """Dollars of this piece already gone bad (or gone bad after extra_s more seconds)."""
        return self.redo_cost * (1 - 0.5 ** ((self.age_s + extra_s) / self.half_life_s))


@dataclass
class Task:
    name: str
    restart_cost: float               # dollars to run the whole task again from the start
    waited_s: float                   # seconds in the queue
    pieces: list[Piece] = field(default_factory=list)
    note: str = ""

    def resume_cost(self) -> float:
        """Dollars to repair what has already gone bad, if we resumed right now."""
        return sum(p.spoiled() for p in self.pieces)

    def cost_of_waiting(self, seconds: float = 60) -> float:
        """Extra dollars lost if this task waits `seconds` longer. Rank by this."""
        return sum(p.spoiled(seconds) - p.spoiled() for p in self.pieces)


def plan(queue: list[Task], give_up_ratio: float = 0.7, max_wait_s: float = 1800) -> list[Task]:
    """Return the queue in the order tasks should get a worker."""
    for t in queue:                                          # 1. salvage test
        repair = t.resume_cost()
        if repair > give_up_ratio * t.restart_cost:
            t.pieces = []                                    # drop spoiled state, restart clean
            t.note = f"restart fresh: repairing ${repair:.2f} costs more than 70% of restarting (${t.restart_cost:.2f})"
    starving = [t for t in queue if t.waited_s >= max_wait_s]   # 2. starvation floor goes first
    for t in starving:
        t.note = t.note or "waited past the limit, served now"
    rest = sorted((t for t in queue if t.waited_s < max_wait_s),
                  key=lambda t: t.cost_of_waiting(), reverse=True)  # 3. biggest loss first
    for t in rest:
        t.note = t.note or f"loses ${t.cost_of_waiting():.4f} per extra minute of waiting"
    return starving + rest


if __name__ == "__main__":
    a = Task("A audit", restart_cost=4.20, waited_s=6 * 60, pieces=[
        Piece("26 ledger extracts", redo_cost=3.50, half_life_s=11 * 60, age_s=4 * 60),
        Piece("warehouse session", redo_cost=0.70, half_life_s=95, age_s=60)])
    b = Task("B summary", restart_cost=5.10, waited_s=22 * 60, pieces=[
        Piece("8 reference PDFs", redo_cost=5.10, half_life_s=6 * 86400, age_s=55 * 60)])
    c = Task("C onboarding", restart_cost=1.30, waited_s=3 * 60, pieces=[
        Piece("inventory lock", redo_cost=1.30, half_life_s=5 * 60, age_s=2 * 60)])
    d = Task("D old report", restart_cost=1.90, waited_s=10 * 60, pieces=[
        Piece("40 database cursors", redo_cost=2.40, half_life_s=20 * 60, age_s=4 * 3600),
        Piece("expired credential", redo_cost=0.40, half_life_s=60, age_s=4 * 3600)])
    queue = [a, b, c, d]

    print("If A and B each wait 10 more minutes:")
    print(f"  A loses ${a.cost_of_waiting(600):.2f}   B loses ${b.cost_of_waiting(600):.4f}")
    print("Longest-wait-first order:", ", ".join(t.name for t in sorted(queue, key=lambda t: -t.waited_s)))
    print("Loss-first order:")
    for i, t in enumerate(plan(queue), 1):
        print(f"  {i}. {t.name:13} {t.note}")
