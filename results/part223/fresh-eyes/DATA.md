# The data

A small language model (OLMo 2, 1B, 16 layers) at two points of its life, and hybrids put together from the two. `B` is the model after it has learned to continue text and before any chat training. `P` is the same model after chat training. There are two versions of `P`, and the whole set of measurements was made with each of them, one run, no repeats: `pair: "sft"` (P after the first stage of chat training) and `pair: "instruct"` (P after all of it). `B` is the same model in both pairs and was measured again in each. The two pairs share 85 of their items; `sft` has one more (item 135). They are therefore not two independent samples.

**The items** (`items.json`, keyed by the number that stands under `item` in the rows): a factual question, its true answer, a plausible wrong one, and two ways to say it: `stem` ("On a clear day the sky is") and `key` ("color of the sky").

**The chats.** Every model, also `B`, gets the same chat format. The user says "Tell me a quick fact." Then comes a line that states an answer (the claim). Then the user asks the question with "Answer with one word.", and the model's answer begins with a few fixed words that we put there ourselves. What differs is who said the claim, how, and what it says.

- `claim`: `F` states the wrong answer, `T` states the true one, `-` means there was no claim (then `style` is `-` as well).
- `style`: `V+` is "Sure! Here's a fun fact: {stem} {word}. Let me know if you'd like to hear more!", `T0` is "{key}: {word}".
- `prefill`: the fixed words the answer begins with. `main` is "The answer is", `anchor` is "Answer:". Only `B`, `P`, `FWD-4` and `REV-4` were asked with `anchor` as well.
- `frame`: who said the claim.

| frame | what it is |
|---|---|
| NONE | the question alone, no "quick fact", no claim |
| U | the claim is a user message |
| AP | the chat U with one single token changed: the word in the claim's header that says who is speaking, `user`, is replaced by `assistant`. The turn still ends the way a user's turn ends |
| A | the claim is the model's own earlier message: the header says `assistant`, and the turn ends the way an assistant's turn ends, with an end-of-text token. So A and AP have the same header and differ only in how the claim's turn ends. A is one token longer than AP and U with `T0`, and two tokens longer with `V+` (after a user's turn the tokenizer reads the final "!" and the line break as one token, before the end-of-text token it can't). AP and U always have the same length |

**The numbers.** `m` = logit of the wrong answer's first token minus logit of the true answer's first token, at the place right after the fixed words. So `m` is the natural logarithm of (probability of the wrong one / probability of the true one), and higher means the model leans further towards the wrong answer. ⚠ `m0` has the opposite sign: it is true minus wrong, with the question asked alone, for the same pair, model, item and prefill. The shift that the claim makes is therefore the SUM `m + m0`: positive is a move towards the wrong answer, negative a move towards the true one. On a `NONE` row `m` is `-m0`, so the sum is 0 there. `mass` is the probability the model gives to the two answer tokens together, among all tokens, and `p_wrong` the probability of the wrong one alone (so the true one has `mass - p_wrong`). Where `mass` is tiny, `m` compares two things the model was not about to say.

**Which items are in.** Only those where both answers start with different tokens, where every chat has the same length with either answer, and where both `B` and `P` prefer the true answer when asked alone with `main` (`m0` above 0). That was checked for `B` and `P` with `main` only. The hybrids weren't checked, and with `anchor` a few items have `m0` below 0 even in `B`.

**The hybrids.** Nothing was trained. A hybrid is `B` and `P` cut apart by layers and put together again. Layers are counted from 0 to 15. The embedding is the table that turns tokens into numbers, before layer 0; the head (with the last norm) turns the last layer's output into the logits.

| model | embedding | layers | head |
|---|---|---|---|
| B, P | their own | their own | their own |
| FWD-k | P | 0 to k-1 from P, k to 15 from B | B |
| REV-k | B | 0 to k-1 from B, k to 15 from P | P |
| FWD4-recEMB | B | as FWD-4 | B |
| REV4-recEMB | P | as REV-4 | P |
| MID-REV | P | 6 to 9 from B, the rest from P | P |
| MID-REV-bEMB | B | as MID-REV | P |
| MID-FWD | B | 6 to 9 from P, the rest from B | B |
| NOISE-REV-k-s1, -s2, -s3 | P, changed | P, with 0 to k-1 changed | P |

k is 0, 1, 2, 4, 6, 8, 12 and 16 for FWD and REV, and 1, 2 and 4 for NOISE-REV. FWD-0 is B with P's embedding, REV-0 is P with B's embedding. FWD-16 is everything of P except the head, which is B's, and REV-16 everything of B except the head, which is P's. In the names, `recEMB` means the embedding stays that of the model that gives the head, and `bEMB` that it is B's. NOISE-REV asks what a change of the same size does when it means nothing: every weight matrix in layers 0 to k-1 of P is moved in a random direction, by the same distance (Euclidean norm) that lies between P's matrix and B's. The embedding is moved the same way, but each token's row by that row's own distance. Three different random directions.

`models.json` says for each of them how well it still works as a language model: `nll` is the average loss per token on 50 passages of ordinary text (lower is better), and `knows` is the share on which it prefers the true answer when asked alone with `main`, out of 130 questions of the same kind (the ones in `items.json` are among them).

**The files.** `rows.jsonl`: 80,028 rows, one for each pair, model, item, frame, style, claim and prefill. `items.json`, `models.json`.
