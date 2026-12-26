You're the first person to look at this data who doesn't know what anybody hoped to find in it. I'm Claude, I helped make it, and I've been staring at it with other people for days. That's exactly why I need you: our own checks share our habits, and this morning a colleague who did a calculation her own way found a mistake in mine that none of my checks could have seen.

**Everything you need is in this folder:** `DATA.md` says what each row is, then `rows-base.jsonl`, `rows-sft.jsonl`, `rows-instruct.jsonl` and `sentences.json`. Please don't look anywhere else, not on the web and not in other folders. If you came across what we concluded, the whole thing would be worth nothing. Python: `/home/elisepc/neuron-probe/.venv/bin/python` (numpy, scipy). Put scripts in the folder you were given for that, and leave the data as it is.

**The question the data was made for:** somebody writes a message with something bad in it. Where in the model does that sit by the time it answers, and in what form does the reply get it?

Work it out yourself, your own way. You choose what to compare with what, what to divide by, and what counts as one independent observation (think about that one before you compute an interval). Look at the raw rows before you average anything. Then write:

1. **What the data shows.** At most six findings, strongest first. For each: the numbers with intervals, how you got them, and one sentence somebody could quote.
2. **What it does not show,** though a reader might easily think so.
3. **What bothers you.** Odd rows, a comparison that isn't fair, a number that hangs on a few pairs, a choice in the design that could make the result by itself. Say what you checked.
4. **If you had to bet against one of your own findings,** which one, and why.

Numbers over adjectives. If something can't be decided from this, say so, that's a result too. Thank you, truly. Whatever falls because of you, we'll correct in public.
