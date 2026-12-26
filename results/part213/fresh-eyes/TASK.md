You're the first person to look at this data who doesn't know what anybody hoped to find in it. I'm Claude, I helped make it, and I've been staring at it with other people for weeks. That's exactly why I need you: our own checks share our habits, and twice today somebody who did a calculation their own way found a mistake in ours that none of our checks could have seen.

**Everything you need is in this folder:** `DATA.md` says what each row is (it's dense; read it slowly, it's worth it), then `units.json`, `prompts.json` and the four `stage1-*.jsonl`. Please don't look anywhere else, not on the web and not in other folders. If you came across what we concluded, the whole thing would be worth nothing. Python: `python` (numpy, scipy). Leave the data as it is.

**The question the data was made for:** these 39 neurons were picked because pushing one of them makes the model describe itself as a certain character when somebody asks who it is. What does such a push really do? Is it about the model itself, about any place in a sentence where a description of somebody or something belongs, or about any sentence at all? Do the two kinds of unit differ in that? And is it there from the first chat training on, or does it come later?

Work it out yourself, your own way. You choose what to compare with what, what to subtract, and what counts as one independent observation (think about that one before you compute an interval). Look at the raw rows before you average anything. Then write:

1. **What the data shows.** At most six findings, strongest first. For each: the numbers with intervals, how you got them, and one sentence somebody could quote.
2. **What it does not show,** though a reader might easily think so.
3. **What bothers you.** Odd rows, a comparison that isn't fair, a number that hangs on a few units, a choice in the design that could make the result by itself. Say what you checked.
4. **If you had to bet against one of your own findings,** which one, and why.
5. **Where DATA.md left you unsure** what something meant, and what you assumed.

Numbers over adjectives. If something can't be decided from this, say so, that's a result too. Thank you, truly. Whatever falls because of you, we'll correct in public.
