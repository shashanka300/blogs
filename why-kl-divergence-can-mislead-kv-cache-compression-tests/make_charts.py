"""Rebuild the two charts in this post (needs matplotlib)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
BLUE, GRAY, INK, SOFT, BG = "#257de0", "#b5b5b5", "#191919", "#666666", "#ffffff"
def chart(fn, title, sub, rows):
    fig, ax = plt.subplots(figsize=(10, 4.4), dpi=160, facecolor=BG); ax.set_facecolor(BG)
    for i, (name, note, k, n, hot) in enumerate(rows):
        ax.barh(-i, 100 * k / n, height=.42, color=BLUE if hot else GRAY)
        ax.text(-2, -i + .1, name, ha="right", va="center", fontsize=13, color=INK, weight="bold" if hot else "normal")
        ax.text(-2, -i - .19, note, ha="right", va="center", fontsize=10.5, color=SOFT)
        ax.text(100 * k / n + 1.5, -i, f"{k} of {n}  ({100*k/n:.0f}%)", va="center", fontsize=13, color=INK)
    ax.set_xlim(0, 125); ax.set_ylim(-len(rows) + .45, .55); ax.axis("off")
    ax.plot([0, 0], [-len(rows) + .6, .4], color=SOFT, lw=1)
    fig.subplots_adjust(left=.34, right=.98, top=.78, bottom=.04)
    fig.text(.03, .92, title, fontsize=17, weight="bold", color=INK); fig.text(.03, .845, sub, fontsize=11.5, color=SOFT)
    fig.savefig(fn, facecolor=BG); plt.close(fig)
chart("chart-1-replay.png", "Same KL score, very different results", "Correct answers in free generation. 6 maths problems at 3 memory targets.",
      [("Simple rule, same KL", "46–54% of the cache", 17, 18, False), ("My plan", "25–40% of the cache", 11, 18, True), ("Simple rule, same memory", "25–34% of the cache", 4, 18, False)])
chart("chart-2-one-cut.png", "Used once, the plan picks well", "Correct answers when the plan makes one cut and later tokens are kept whole.",
      [("Full cache", "nothing removed", 18, 18, False), ("My plan", "one cut", 51, 54, True), ("Same plan, shuffled", "same memory, random tokens", 38, 108, False)])
