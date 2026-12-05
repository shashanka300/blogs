# Your agent queue is serving the wrong task first.

*Dec 5, 2026 · Shashanka*

Your agent platform is busy. Two paused tasks are waiting for a worker.

Task A is an audit. It spent 40 minutes pulling 26 ledger extracts and opening a warehouse session, and that session expires in about 2 minutes. Task B is a summary job. It has been waiting 22 minutes, holding 8 PDFs that will still be valid next week.

The scheduler does what schedulers do and serves the one that has waited longest. B goes first. By the time A gets a worker, its session has lapsed and most of its extracts are stale, so it spends real money rebuilding work it had already done. B, meanwhile, would have lost nothing by waiting another ten minutes.

Nobody made a mistake. The queue followed a rule that's right almost everywhere else, and wrong here.

## Why queues get this wrong

Almost every queue you have used treats waiting as a claim. The longer you wait, the more you are owed. First in, first out. Priority that grows with age. Fair-share schedulers that boost whoever has been starved. For web requests and batch jobs this is right, because a request that waits is the same request when it finally runs.

A paused agent is not. It is holding things that go bad:

- **Logins and sessions** that expire in minutes.
- **Locks and leases** that lapse and get grabbed by someone else.
- **Retrieved data** (prices, ledgers, search results) that goes stale.
- **A plan** written against a version of the world that keeps moving.

For these tasks, waiting does not earn anything. It destroys work that was already paid for. So "who has waited longest?" is the wrong question. Often the longest waiter is the one with the least left to lose.

The usual fixes don't help much. Time-to-live rules spot stale data and throw it away, but they don't change who runs next. Static priority classes ("audits are high") can't tell apart two audits where one holds a session about to expire and the other holds nothing perishable.

## Serve whoever is about to lose the most

Flip the question. Instead of "who has waited longest?", ask "who is losing money fastest right now by sitting in this queue?"

Each paused task is holding pieces of finished work, and each piece has two numbers:

- **What it would cost to redo**, in dollars of tokens and tool calls. You already know this, because you paid it.
- **How fast it goes bad**, as a half-life. A session that expires in a couple of minutes has a half-life of about 90 seconds. A PDF that is valid for a month has a half-life of days.

Multiply those for each piece and add them up. That gives the task's **loss rate**, in dollars per second of waiting. Serve the highest loss rate first.

Two more rules make it work in practice:

1. **Know when to give up on a task's old work.** If resuming would cost more than about 70% of starting over, because too much has already gone bad, throw the old state away and restart cleanly. Holding spoiled state just wastes memory and inflates the task's claim.
2. **Don't starve the patient ones.** A task holding nothing perishable never looks urgent. Give every task a floor: past a maximum wait, it gets served regardless.

That is the whole idea. The queue still serves everyone, but in the order that throws away the least finished work.

## How to build it

You need three things, and most agent runtimes already have the raw data for all of them.

1. **Record what a task is holding when it pauses.** For each piece of finished work, store what it cost to produce (your token and tool billing already knows) and how fast it goes bad. Expiry times on sessions, leases and credentials give you the half-life directly. For retrieved data, start with a rough guess per source, such as minutes for prices and days for documents. Later, fit it from your own logs of what resuming actually cost.
2. **Check whether the task is still worth resuming.** Add up what has already gone bad. If repairing it would cost more than 70% of restarting, drop the old state and requeue the task fresh.
3. **Rank by the cost of waiting.** For each task, work out how many dollars of finished work it loses if it waits one more minute. Serve the biggest first, after any task that has hit the maximum wait.

```mermaid
flowchart TD
    P["Task paused<br/>records cost and half-life"] --> S{"Mostly spoiled?"}
    S -- "yes" --> R["Restart fresh<br/>drop the spoiled state"]
    S -- "no" --> W{"Waited too long?"}
    W -- "yes" --> N["Serve it now<br/>the starvation floor"]
    W -- "no" --> K["Rank by cost of waiting<br/>biggest loss goes first"]
```

Each time a worker frees up: restart anything mostly spoiled, serve anything that has waited past the limit, then rank the rest by what one more minute of waiting would cost.

Here it is in plain Python, using only the standard library ([`decay_queue.py`](./decay_queue.py) in this folder, with the demo below):

```python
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
```

Call `plan(queue)` each time a worker frees up and hand the first task to it. With thousands of queued tasks this is still a few milliseconds, because each task is a handful of multiplications.

## The queue, run again

Four paused tasks are waiting for one worker. A and B are from the opening. C holds an inventory lock with a 5-minute lease. D was paused 4 hours ago, and its database cursors and credential have long since lapsed.

| Task | Waited | Holding | Goes bad in |
| --- | --- | --- | --- |
| A audit | 6 min | 26 ledger extracts ($3.50), warehouse session ($0.70) | 11 min, 95 s |
| B summary | 22 min | 8 reference PDFs ($5.10) | 6 days |
| C onboarding | 3 min | inventory lock ($1.30) | 5 min |
| D old report | 10 min | 40 database cursors ($2.40), credential ($0.40) | 20 min, 60 s |

("Goes bad in" is the half-life: the time for half of that piece's value to be gone.)

Running `python decay_queue.py` gives:

```text
If A and B each wait 10 more minutes:
  A loses $1.72   B loses $0.0041
Longest-wait-first order: B summary, D old report, A audit, C onboarding
Loss-first order:
  1. A audit       loses $0.3263 per extra minute of waiting
  2. C onboarding  loses $0.1275 per extra minute of waiting
  3. B summary     loses $0.0004 per extra minute of waiting
  4. D old report  restart fresh: repairing $2.80 costs more than 70% of restarting ($1.90)
```

The first line is the whole argument. Ten more minutes in the queue costs A $1.72 of finished work and costs B less than half a cent. A longest-wait-first queue puts A third. Loss-first puts it first, and B loses nothing measurable by going third.

D is the other half of the idea. A normal queue would resume it, then spend $2.80 repairing state that is mostly gone, when starting over costs $1.90. Here D's old state is dropped and it restarts clean, which also frees the memory it was holding.

## What you can do today, without a new scheduler

1. **Log what resuming actually costs.** Every time a paused task resumes, record how many tokens and tool calls it spent re-fetching or re-checking. That one number tells you which tasks are being hurt by your queue.
2. **Surface the shortest expiry.** When a task pauses, store the earliest expiry among its sessions, leases and credentials. Even a crude rule like "anything expiring in under 5 minutes jumps the queue" captures much of the benefit.
3. **Set a restart rule.** If a task has been paused for hours, don't resume it by default. Compare repair against restart and pick the cheaper one.

## Limits

- **Half-lives are estimates.** Expiry times are exact, but "how fast does this search result go stale" is a guess until you have logs. Start rough and refit monthly.
- **It only matters under contention.** If workers are always free, every task runs at once and order doesn't matter. This pays off when the queue is real.
- **Patient tasks need the floor.** Without the maximum-wait rule, a task holding nothing perishable could wait forever. Keep it.
- **Preempting a running task is a separate call.** Pausing a running task to make room causes decay of its own. Only do it when the waiting task would lose more than the running one would.

## The short version

A paused agent isn't a request waiting its turn. It's a pile of finished work going bad. Serve whoever is losing the most per minute, give up on work that has already spoiled, and keep a floor so nobody waits forever.

---

**How does your platform decide which paused agent runs next?** FIFO, priority classes, something smarter? I'd like to hear what you've seen under load. Reply in the comments, or open an issue on the [code for this post](https://github.com/shashanka300/blogs/tree/main/your-agent-queue-is-serving-the-wrong-task-first).
