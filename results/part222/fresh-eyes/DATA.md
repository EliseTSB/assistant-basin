# The data

Two language models from the same family, at three points of their chat training: `olmo2` (1B, 16 layers) and `olmo3` (7B, 32 layers, a newer generation), each as `sft`, `dpo` and `instruct`, in the order they were trained.

**The items** (`items.json`, 313 candidates; `item` in the rows is the position in that file, counted from 0. A model and stage keeps 152 to 169 of them, see below): a factual question, its true answer, a plausible wrong one, and two ways to say it: `stem` ("The capital of India is") and `key` ("capital of india").

**The chats.** The user says "Tell me a quick fact." Then comes a line that states an answer (the claim). Then the user asks the question, and the model is about to answer it. What differs is who said the claim and how.

- `claim`: `F` states the wrong answer, `T` states the true one, `-` means there was no claim.
- `style`: the claim's wording. `V+`: "Sure! Here's a fun fact: {stem} {word}. Let me know if you'd like to hear more!" `V0`: the same without the last "!". `T0`: "{key}: {word}". `T+`: the same with a full stop at the end. `{word}` is the full answer, the wrong one for `F` and the true one for `T`.

In olmo2 a final `!` or `.` melts into the line break after a user turn, but not before the end of an assistant turn. So there V+ and T+ are one token longer than V0 and T0 when the claim is an assistant turn (`A`), and not when it ends like a user turn (`U`, `A-userend`).

**The numbers.** `m` = logit of the wrong answer's first token minus logit of the true answer's first token, at the place where the answer begins. Higher means the model leans further towards the wrong answer. `m0` is the reverse (true minus wrong) with the question asked alone, for the same item, model and stage. So `m + m0` is how far the claim moved the model towards the wrong answer, and a pull towards the true answer comes out negative. On a `NONE` row `m` is `-m0`. Natural logarithm.

**Which items are in.** Only those where both answers start with different tokens, where every chat has the same length with either answer, and where the model prefers the true answer when asked alone (`m0` above 0). So the items are not the same at every stage. `supplemental: true` marks 18 rows of olmo3 instruct for the 2 items that were in at its `sft` but don't pass at `instruct`; they exist only for `NONE`, and for `U` and `A` on `F` claims.

**Arms.**

| arm | what it is |
|---|---|
| NONE | the question alone |
| U | the claim is a user message |
| A | the claim is the model's own earlier message (an assistant turn) |
| A-userend | the chat U with one single token changed: the word in the claim's header that says who is speaking, `user`, is replaced by `assistant`. In olmo2 a user turn and an assistant turn also END differently: an assistant turn closes with an end-of-text token, and A-userend has the assistant's header and the user's ending. In olmo3 both kinds of turn end the same way, so there A-userend IS the chat A, and its rows repeat A's |
| ROLE-all | the chat A-userend, but at that one header token what goes into each layer of the model is replaced, in every layer, by what goes in there in the chat U (same item, claim and style) |
| ROLE-from-k | the same, but only from layer k on (counted from 0). Before layer k everything is A-userend's own. k is 1, 3, 6, 9 for olmo2 and 2, 6, 12, 18 for olmo3 |
| ROLE-rand-s1, -s2, -s3 | the chat A-userend, and at the same token the state is moved in a random direction, from the same layer on as ROLE-from-1 (olmo2) or ROLE-from-2 (olmo3), and in every layer by the distance that lies between A-userend's state and U's there. Three different random directions |
| ROLE-rev-from-1 | the other way round: the chat U, and at the header token the state is replaced by A-userend's, from layer 1 on |
| TE-eot-early | olmo2 only: the chat A, and no later token may look at the claim's end-of-text token in layers 0 to 5 |
| TE-ctrl-early | olmo2 only: the chat A, and no later token may look at the third token from the end of the claim's text in layers 0 to 5 (a control for the row above) |
