# Why KL Divergence Can Mislead Your LLM KV Cache Compression Tests

*Dec 24, 2026 · Shashanka*

You've found a way to shrink your LLM's KV cache. You run the full model and the compressed one over the same text, compare their predictions, and the KL divergence is tiny. The compressed model looks almost identical to the original, at a fraction of the memory.

Then you let it write its own answers, and it starts getting them wrong.

That happened to me. The score wasn't buggy, and it wasn't useless either. It was answering a narrower question than the one I cared about. Here is where the gap came from, and how to check for it before you trust a memory saving.

## What the KL test measures

The KV cache is the set of notes a language model keeps on every token it has read. It grows with the text, so people try to shrink it by dropping some notes or storing cheaper versions.

A common way to test this is **teacher forcing**. You take an answer the full model has already written and feed it to the compressed model one token at a time. At each step you ask how far its prediction is from the full model's. KL divergence is that distance. Add it up over the answer and you get one number, where lower is better.

It's popular for good reasons. It is fast and repeatable, and it picks up small changes that a right-or-wrong score would miss.

But look at what the compressed model never has to do. If it would have picked a different word, the test ignores that and feeds it the original word anyway. It is put back on the path at every step.

Real generation doesn't do that. One different word becomes part of the text, and everything after it builds on that word.

## A plan that looked excellent

I was working with [Ouro-1.4B](https://arxiv.org/abs/2510.25741), a *looped* model. It runs each token through the same layers four times and keeps separate notes for each pass, so its cache is four times larger than usual.

I built a planner that worked backwards from finished answers. For each old token, it chose between keeping all four sets of notes, keeping two, keeping one, or dropping the token. It could see the whole answer in advance, so it knew what the model was going to need. It then searched for the plan with the lowest KL inside a memory limit.

I compared it with simple rules, such as "keep the last 32 tokens and drop the rest". With a quarter of the full cache:

- **The best simple rule** had a KL of about 240.
- **My plan** had a KL of about 5.7.

That is roughly 40 times lower. To match my plan's score, a simple rule needed about 47% of the cache. On paper, I had cut the memory almost in half for the same quality.

## Then the model wrote its own answers

Next I let the model write freely, using the same plans on the same six maths problems. I tried three memory limits, which gives 18 attempts per method.

![Bar chart of correct answers in free generation. Simple rule with the same KL: 17 of 18. My plan: 11 of 18. Simple rule with the same memory: 4 of 18.](./chart-1-replay.png)
*The top two bars had similar KL scores. They didn't have similar results.*

Part of the promise held up. With similar memory, my plan got 11 right and the simple rule got 4.

The headline claim didn't. The KL score had said my plan was as good as a simple rule using far more memory, about half the cache. That rule got 17 right. There wasn't a single attempt where my plan was right and that rule was wrong.

So the saving existed only while the model was being held on the original path.

## The plan was written for a different answer

I then checked how long each answer matched the full model's, word for word. With my plans, the typical answer split off after 30 to 58 tokens. These answers run to a few hundred.

Splitting off isn't a failure in itself. There are many ways to write a correct solution, and the simple rules that did well split off early too, often after 50 to 75 tokens.

The difference is what each method does next. A rule like "keep two sets of notes for every old token", which is what those simple rules did, doesn't care which words were written. My plan was a list of positions: keep token 140, drop token 141. Token 140 was worth keeping because it held a number the original answer came back to. In the new answer, position 140 might be a comma.

It's like following directions written for another route. "Take the third left" was good advice until the first wrong turn.

## Was the plan bad, or just out of date?

Those two problems need different fixes, so I ran one more test.

This time I used each plan **once**. I stopped at a point in the original answer, removed what the plan said to remove from the text so far, and let the model finish on its own. Everything written after the cut was kept whole.

For comparison, I shuffled each plan. The shuffled version used the same amount of memory but spent it on random tokens.

![Bar chart of correct answers after a single cut. Full cache: 18 of 18. My plan: 51 of 54. Same plan shuffled: 38 of 108.](./chart-2-one-cut.png)
*With one cut, the choice of tokens matters a great deal, and the plan chooses well.*

The plan got 51 of 54. The shuffled plans got 38 of 108.

So the planner did know which tokens mattered. That fits the idea that its choices went out of date as the new answer drifted. It isn't proof, because this test was also easier: keeping all the later tokens gives the model more to work with.

## KL is still useful

I don't think the lesson is to throw the metric away. In a separate check, I scored a set of *fixed* rules by KL and compared that ranking with how they did in free generation. The two orders mostly agreed.

The trouble starts when you **optimise against one recorded answer**. A fixed rule can't memorise the recording. A planner that searches hundreds of choices to lower the score on that exact text can, and mine did.

If you've trained models, you'll recognise this as overfitting. I had tuned on one answer and then measured on the same one.

I'm not the first to hit this gap, either. [SinkLoop](https://arxiv.org/abs/2612.26528), a recent paper on compressing looped models, also warns that this kind of KL score doesn't predict free generation.

## How to test KV cache compression properly

This is the order I'd use now:

**1. Use KL to rule things out.** A terrible score is a good reason to stop. A great score only earns a method the next test.

**2. Let the model write its own answers.** Compare final answers, and count how many never finish.

**3. Compare at equal memory and at equal KL.** Equal memory told me my plan was useful. Equal KL told me the saving wasn't real. I needed both.

**4. Measure where answers split.** It takes a few lines ([`first_split.py`](./first_split.py) in this folder):

```python
def first_split(reference: list[int], generated: list[int]) -> int:
    """How many tokens match before the two answers part ways."""
    for step, (a, b) in enumerate(zip(reference, generated)):
        if a != b:
            return step
    return min(len(reference), len(generated))
```

An early split is fine for a rule that adapts to what is being written. It's a warning sign for anything decided in advance.

**5. Shuffle your method's choices.** Keep the memory the same and randomise which tokens get it. If the shuffled version does as well, your method isn't really choosing anything.

**6. Be careful with "perfect knowledge" baselines.** A planner that sees the future is often presented as the upper limit. Mine was the best it could find for one particular future, and the model didn't follow it.

## What this doesn't show

- **It's a small test.** The first chart covers six problems at three memory limits, and the second reuses the same six. The large gaps are worth taking seriously. A difference of one or two answers isn't.
- **It's one small model on school-level maths.** Longer answers or other models could behave differently.
- **My KL score skipped line breaks.** I left out steps where the model was deciding whether to start a new line, because they swamped everything else.
- **My planner wasn't perfect.** It searched for good plans and had no guarantee of finding the best one.

## The short version

Teacher forcing asks, "Would the model agree with this answer?" Your users need to know, "Can the model still write a good one?" A low KL score answers the first question. Only free generation answers the second.

---

**Have you had a compression method look great on KL and fall apart in generation?** I'd like to hear what gave it away. Reply in the comments, or open an issue on the [code for this post](https://github.com/shashanka300/blogs/tree/main/why-kl-divergence-can-mislead-kv-cache-compression-tests).
