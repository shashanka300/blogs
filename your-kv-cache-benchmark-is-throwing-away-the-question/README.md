# Your KV cache benchmark is throwing away the question.

*Dec 24, 2026 · Shashanka*

You give every KV cache eviction rule the same budget: keep 50% of the old tokens. It looks like a fair test. But if that 50% is counted from the tokens seen so far, half the question is gone before the model writes its first word.

I fell for this. On 141 maths problems, my trained rule got 98 right and my version of H2O, a well-known published rule, got 3. Then I gave every rule a fixed amount of memory instead, and a rule you can write in one line beat mine.

Here is how the budget broke the test, and five checks that would have caught it.

## Looped models need four times the cache

When a language model writes, it keeps notes on every token it has read so far. This is the KV cache, and on long tasks it can take more memory than the model itself.

I was working with [Ouro-1.4B](https://arxiv.org/abs/2510.25741), a *looped* model. It runs each token through the same layers four times, which makes a small model act like a deeper one. The catch is that every pass keeps its own notes, so the cache is four times bigger.

There are two ways to shrink it: store fewer passes per token, or store fewer tokens. I did the first by keeping one pass for older tokens. Then I went after the second, called eviction: once the budget is full, choose which old tokens to throw away for good.

I compared several rules:

- **Most recent.** Keep the newest tokens.
- **[H2O](https://arxiv.org/abs/2306.14048).** Keep half recent tokens and half "heavy hitters", the tokens that have received the most attention. I ran it two ways: one choice shared by the whole model, and a separate choice for each layer.
- **Question + recent.** Never drop the question if it fits, then keep the newest tokens.
- **Question + numbers + recent.** The same, but tokens containing digits come before other tokens.
- **Mine.** A small network, fitted on about 40 other maths problems, that scores each token by how much it is likely to matter later.

## 98 to 3 was too good

I told every rule to keep 50% of the old tokens. Out of 141 short maths problems:

| Rule | Correct |
| --- | --- |
| H2O, shared | 3 |
| H2O, per layer | 8 |
| Question + recent | 7 |
| Question + numbers + recent | 42 |
| **Mine** | **98** |
| *Full cache* | *128* |

On the problems where only one of us was right, my rule beat shared H2O 96 to 1. No statistical test was going to call that luck.

But 3 out of 141 is not a weak baseline. It's a broken one. H2O is a respected method, and losing half the old tokens shouldn't destroy it. So before writing anything up, I read what it had actually generated.

The answers were fluent, well organised and wrong in the same way. The steps made sense, but the numbers weren't the ones in the question:

- **Ducks.** They lay 16 eggs a day in the question. In the answer they lay 3.
- **A download.** A 200 GB file at 2 GB a minute became an 8 GB file at 1 GB a minute.
- **Dog walking.** 10 dogs at half an hour each became 3 dogs at an hour each.
- **A house flip.** An $80,000 house with $50,000 of repairs became a $100,000 house with $20,000 of repairs.
- **A sprint.** 60 metres became 100.

The duck answer even complained that "the problem does not specify the price per egg". It does: $2.

The model wasn't failing at maths. It could no longer see the question, so it made up numbers that sounded right.

## The budget cut the question in half

My budget was a share of the old tokens *so far*. That sounds fair, and every rule got the same treatment. But look at when it bites.

A typical question here is 97 tokens long. A few tokens are always protected, which leaves 77 that can be evicted. When the model is about to write its answer, those 77 are the only old tokens there are. "Keep 50%" means 39 slots, so about half of the question is gone before the answer begins. Eviction is permanent, so it never comes back.

```mermaid
flowchart TD
    Q["Question read<br/>77 tokens can be evicted"] --> M["Moving budget<br/>50% of tokens so far"]
    Q --> F["Fixed budget<br/>50% of the final length"]
    M --> M2["39 slots<br/>half the question is lost"]
    F --> F2["188 slots<br/>the whole question fits"]
```

The same "keep 50%", two meanings. With a moving budget, the question is cut before the answer starts. With a fixed budget, there is room for all of it.

It also means my "keep the question" baselines had never been able to keep the question. I had built a test where the most sensible simple strategy was impossible, then celebrated beating it. My rule was winning at a strange game: choosing which half of the question to lose.

A real system is more likely to have a fixed amount of memory. So I gave every rule the same constant number of slots and ran them again.

## With a fixed budget, a one-line rule wins

These are the same 60 problems under both budgets, all at "keep 50%":

| Rule | Moving budget | Fixed budget |
| --- | --- | --- |
| H2O, shared | 1 | 28 |
| H2O, per layer | 4 | 42 |
| Question + recent | 1 | 48 |
| Question + numbers + recent | 18 | **53** |
| **Mine** | **38** | 47 |
| *Full cache* | *52* | *52* |

"Question + recent" went from 1 to 48. A rule you can write in one line matched my trained network, and adding "keep the numbers" beat it: right on 6 problems I missed, wrong on none that I got.

You might object that the fixed budget simply holds more on average, and it does: 25% of the full cache against 20%. But the pattern survives with less memory too. At "keep 25%", the fixed budget averages 18%, *below* the moving one, and "question + recent" still gets 17 instead of 1. When the memory is available matters, not just how much there is.

At that tighter setting my rule did still lead, 34 to 20 over the best simple rule. So there was one claim left to test.

## On long answers, my method came last

I had tested on short answers of around 300 tokens. The reason to evict at all is long ones. So I took 40 problems from a harder maths set, with answers of 800 to 2,500 tokens, and set the rule before the scores came in: if my method doesn't clearly beat the simple ones here, I drop it.

| Rule, fixed budget | Keep 10% | Keep 25% |
| --- | --- | --- |
| H2O, per layer | 5 | **23** |
| Question + recent | **13** | 18 |
| Question + numbers + recent | 4 | 17 |
| **Mine** | 1 | 8 |
| *Full cache* | *33* | *33* |

It came last in both columns. The baseline I had "beaten" 98 to 8 now won 23 to 8.

The winner also depends on the column. Per-layer H2O is best at 25% and "question + recent" is best at 10%. On short problems it was "question + numbers + recent" or mine. Four settings, and no rule wins more than one. If I had stopped at any single table, I'd have reported a different best method.

## Five checks for your own benchmark

Everything here is in this folder: [`results.csv`](./results.csv) has right or wrong for every problem and rule, and [`budget_check.py`](./budget_check.py) rebuilds the tables using only the standard library. The two budgets are the heart of it:

```python
WINDOW, PINNED = 16, 4      # the last 16 tokens and the first 4 are never evicted


def moving_budget(share: float, tokens_so_far: int) -> int:
    """Keep a share of the old tokens seen SO FAR. Tiny when the answer starts."""
    return math.ceil(share * max(0, tokens_so_far - WINDOW - PINNED))


def fixed_budget(share: float, final_length: int) -> int:
    """One constant number of slots for the whole run."""
    return math.ceil(share * max(1, final_length - WINDOW - PINNED))
```

```text
A 97-token question: 77 of its tokens can be evicted when the answer starts.
  keep 25%: moving budget has  20 slots, fixed budget has  94
  keep 50%: moving budget has  39 slots, fixed budget has 188
```

That printout takes a second. I should have looked at it before the first run, not after the last one.

Five checks I'd run first next time, for cache eviction or any comparison with a budget in it:

1. **Read the baseline's outputs.** A score near zero is a bug report. Reading a handful of answers told me more than the p-value did.
2. **Print the budget at every step, not just the average.** Two setups with the same average can behave completely differently.
3. **Check that the obvious strategy is possible.** If the simplest sensible rule can't do its job under your setup, beating it means nothing.
4. **Add the one-line rule.** I had compared against published methods. The rule that hurt me was "keep the question and the recent stuff".
5. **Decide what would make you stop before you see the scores.** There is always one more reason to retrain and retry. A rule set in advance makes the call for you.

## Two more things worth knowing

Two smaller findings from the same project that may save someone time:

- **One layer can matter more than a clever fix.** Storing only the last pass for older tokens wrecked the model: 12 of 60 right, against 52 with everything stored. I built a learned correction that brought it back to 51. Then I tried keeping just the first layer's own notes from the first pass, an exception described in the [2DSD paper](https://arxiv.org/abs/2612.35772). That got 54, using about 32% of the full cache. My correction added nothing.
- **An average can be mostly about formatting.** I was scoring the damage from changing a token's notes by how much the model's predictions shifted. In one test, 97% of that damage came from steps next to a line break, often the choice between a blank line and the next word. I had been optimising hard to protect blank lines.

## Limits

- **One small model, one subject.** Everything is Ouro-1.4B on maths problems. Newer looped models may behave differently, and some, such as NVIDIA's [Dory1.0](https://arxiv.org/abs/2611.03998), already ship a mode that stores a single pass.
- **Small samples.** With 40 to 60 problems, gaps of a few answers mean little. The big swings are solid. The exact order of the middle rules isn't.
- **Not a verdict on H2O.** I ran my own version, on top of one stored pass, on a model it wasn't designed for.
- **Not proof that learned rules can't work.** Mine was fitted for the moving budget, mostly on short problems, and I didn't retrain it. What I can say is that it didn't transfer.
- **My fixed budget knew the answer length.** I set it from the length of the full-cache answer, equally for every rule. A real system would set it from the memory it has.

## The short version

I gave every method the same budget and assumed that made the test fair. But the budget was smallest at the moment the question needed it most, so the sensible rules never had a chance. Before you trust a big win, check that the thing you beat was allowed to do its job.

---

**Has a benchmark setting ever flipped one of your results?** I'd like to hear what it was and how you caught it. Reply in the comments, or open an issue on the [code for this post](https://github.com/shashanka300/blogs/tree/main/your-kv-cache-benchmark-is-throwing-away-the-question).
