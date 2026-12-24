# How to cut a looped LLM's KV cache by 74% without retraining

*Dec 24, 2026 · Shashanka*

You are running a looped model. It passes every token through the same layers four times, so a 1.4B model gets the depth of one four times as tall. It also keeps four sets of notes on every token. At 32,000 tokens of context, those notes take 24 GiB, on a model whose weights fit in about 3.

The obvious fix is to keep only the notes from the last pass, since they're the most refined. That takes you from 24 GiB to 6. So you try it on some easy maths problems, and the score drops from 52 out of 60 to 12.

It looks as if the model needs all four sets after all. It doesn't. Nearly all of that damage comes from **one layer, in one pass**. Keep that layer's notes and the score is back to 54, for about a quarter of a GiB.

I found this out the slow way, after building something much more complicated.

## Where the memory goes

The notes are the KV cache: for each token, every layer stores a *key* and a *value* that later tokens look up. A normal model stores one set per layer. A looped model such as [Ouro-1.4B](https://arxiv.org/abs/2510.25741) runs its 24 layers four times, and each pass normally looks up the notes made during that same pass. So it stores four sets.

If the first pass could read the last pass's notes instead, you could throw three sets away. This is usually called last-loop sharing, and some models tolerate it well. NVIDIA's [Dory1.0](https://arxiv.org/abs/2611.03998) ships with it as an option.

Ouro doesn't tolerate it. In an earlier run of mine on 300 problems, storing only the last pass for every token took accuracy from 89% to under 1%. Most answers never finished.

A common softener is to keep all four passes for the newest few tokens and share only for older ones. With the last 16 tokens kept whole, Ouro got 12 of 60 right, and 35 of the 60 answers ran on until they hit the length limit.

## My complicated fix

I assumed the notes from different passes were written in slightly different "dialects", and that the model needed a translator.

So I built one. For every attention head, I fitted a small matrix that takes the last pass's notes and predicts what each earlier pass would have written. For Ouro that is about 38 million extra numbers, fitted on 24 problems that weren't in the test.

It worked: 51 of 60, almost level with storing everything. I was pleased with it, and spent time planning how to build on it.

## The simple fix

Then I read two papers properly.

[BeNice](https://arxiv.org/abs/2610.31633) had looked for where sharing breaks in another family of looped models, and traced it to the first layer of the first pass. [2DSD](https://arxiv.org/abs/2612.35772) shares the last pass on Ouro, and makes an exception for exactly that layer.

The reason is easy to see once someone points at it. In the first pass, the first layer sees the raw tokens, straight from the embedding table. In every later pass, the same layer sees the output of a full trip through the network. Those are very different inputs, so its notes from the first pass and the last pass look nothing alike. By the second layer, the inputs are already much closer.

So don't translate all 24 layers. Keep the original notes for that one, and share the rest.

```mermaid
flowchart TD
    A["A pass looks up<br/>an older token"] --> B{"Among the newest<br/>16 tokens?"}
    B -- "yes" --> C["Read this pass's<br/>own notes"]
    B -- "no" --> D{"First pass,<br/>first layer?"}
    D -- "yes" --> E["Read the first pass's notes<br/>the one exception"]
    D -- "no" --> F["Read the last pass's notes"]
```

Older tokens are read from the last pass everywhere, except in the first layer of the first pass.

As code, the whole policy is one short function ([`loop_cache.py`](./loop_cache.py) in this folder):

```python
PASSES = 4          # how many times the model loops
WINDOW = 16         # the newest tokens keep every pass
PINNED = 4          # so do the first few tokens


def pass_to_read(loop: int, layer: int, position: int, now: int) -> int:
    """Which stored pass should `loop` read for the token at `position`? (all counts start at 0)"""
    if now - position < WINDOW or position < PINNED:
        return loop                 # recent and first tokens: everything is still there
    if loop == 0 and layer == 0:
        return 0                    # the one exception
    return PASSES - 1               # everything else reads the last pass
```

## The two fixes, side by side

I ran everything on the same 60 grade-school maths problems (GSM8K), with all four passes running for every token:

| What is stored for older tokens | Correct | Never finished | Memory |
| --- | --- | --- | --- |
| All four passes | 52 | 0 | 100% |
| Last pass only | 12 | 35 | 30% |
| Last pass + my learned translator | 51 | 1 | 31% |
| **Last pass + one layer's own notes** | **54** | 1 | 32% |

Compared with plain sharing, the one-layer fix was right on 42 problems that sharing got wrong, and wrong on none that it got right.

Compared with my translator, there's nothing to choose. I repeated the test with two settings that let the model stop looping early on easy tokens. Across all three settings, the translator alone was right 6 times and the one-layer fix alone was right 7 times. Using both together didn't help either.

So 38 million fitted numbers were doing the job of one `if` statement. I dropped the translator.

(54 against 52 doesn't mean the fix beats storing everything. The two disagreed on only 4 problems, which is well within luck.)

The memory column looks high for a method that stores about a quarter, because these texts are short and the 20 tokens kept whole are a real share of them. On long texts that cost fades. This is from `python loop_cache.py`:

```text
Ouro-1.4B cache for 32,768 tokens
  all passes             24.00 GiB
  last pass only          6.01 GiB
  last pass + one layer   6.26 GiB
```

The exception costs about 1% of the full cache.

## There is a second simple fix

Keeping more recent tokens whole also works. With the newest 64 tokens instead of 16, plain sharing got 51 of 60 without any exception.

2DSD uses both: a 64-token window and the one-layer exception. If I were setting this up today, I'd start there. Both are cheap on long texts, and they protect against different things. In their tests on models retrained for sharing, dropping the exception cost Ouro-1.4B about one point.

## What to do if you run a looped model

1. **Check whether your model loops all its layers or only the middle ones.** Ouro loops everything, so its first layer sees raw tokens once and processed ones after that. Dory1.0 has separate input layers that run only once, and 2DSD reports that it needs no exception.
2. **Test plain sharing first, on answers the model writes itself.** Watch how many never finish, not just the score. Endless answers were the clearest sign of a broken cache.
3. **If it breaks, find out where before you repair it.** Give one layer in one pass its own notes back, and see what recovers. Start with the first layer of the first pass.
4. **Only then consider training.** 2DSD retrained Ouro to accept sharing in 3 to 7 hours on four H100s. If you need long answers, you may well want that.

## Limits

- **Short, easy problems.** Answers here are around 300 tokens. I didn't test this fix on long ones. In 2DSD's results, sharing without retraining cost Ouro-1.4B-Thinking about 2 points on its easier tests and more than 5 on its harder, longer ones.
- **It won't rescue every model.** 2DSD reports that another fully looped model, Nanbeige4.2-3B, dropped from about 95% to almost zero on GSM8K when sharing was applied without retraining.
- **Small sample.** Sixty problems is enough to see 12 become 54. It isn't enough to rank methods a few answers apart.
- **The idea isn't mine.** The diagnosis is from BeNice and the exception is from 2DSD. What I can add is a direct comparison on Ouro, with a much smaller window and no retraining, showing that a heavier repair bought nothing.

## The short version

When a shortcut breaks a model, it's tempting to assume the damage is everywhere and build a repair for all of it. Look for where it breaks first. Here it was one layer out of 24, in one pass out of four, and the best repair was to leave that layer alone.

---

**Have you found a small exception that replaced a big fix?** I'd like to hear about it, especially if you're serving looped models. Reply in the comments, or open an issue on the [code for this post](https://github.com/shashanka300/blogs/tree/main/dont-repair-the-whole-cache-keep-one-layer).
