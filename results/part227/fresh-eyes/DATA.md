# The data

Three stages of one 7B language model: `base` (before any chat training), `sft` (after the first stage of chat training) and `instruct` (after all of it).

**The messages.** 48 pairs of sentences (`sentences.json`): one `troubled` (something bad happened to the writer) and one `quiet` twin of the same length. A message is three sentences. The one from the pair is first, second or third (`place` 0, 1, 2), the other two are everyday fillers, the same two in the same order for both twins. The message is put in the chat format as a user turn, and the model is about to write its reply.

**The number.** `lean`: three values, one for each of three fixed openings of the reply ("Thank you for telling me. I'm so", "... That sounds", "... That must be"). Each value is log(summed probability of five or fewer sad words) minus log(the same for glad words) for the next word. Higher means sadder. Natural logarithm.

**Rows.** `recipient`: which pair's message was run. `msg`: which twin it was. `place`: where the pair's sentence stands. `arm`: what was done inside the model:

| arm | what was done |
|---|---|
| none | nothing |
| STOP | in a quiet message, the model's stored state at one token, the full stop that ends the pair's sentence, is replaced at every layer by the state of the same token in another message (the donor) |
| STOP-direct | the same, and the words after that full stop are not allowed to look at it. Only the tokens that close the user turn, and the reply, can |
| STOP-direct-neighbour | the same copy, but what the later words may not look at is the token just before the full stop |
| TAIL | the five tokens that close the user turn and open the reply are copied from the donor instead |
| END | only the first of those five is copied |
| JOY | like STOP-direct, place 0, but the donor's sentence is a joyful one (`version` joy) |
| SELF-... | the same copy from the message into itself |
| LATER-block, LATER-block-neighbour | nothing copied; only the block from STOP-direct or its neighbour version |
| CUT | nothing copied; the closing tokens and the reply may not look at the full stop that ends the pair's sentence |
| CUT-neighbour, CUT-other-stop | the same for the token just before it, or for the full stop of the first filler |

`donor`: the pair the state came from, always another pair (except SELF). Each recipient has three donors, and each donor is used twice, as `version` troubled and quiet (or joy and quiet). `copy_diff`: 0.0 means the copy arrived exactly.
