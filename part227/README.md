# Part 227: the code

The design is `PART227-DESIGN.md` at the top of the repo. Where the code says `DESIGN.md` it means that file, and H1 to H7 and Q1 are 227.1 to 227.10 there.

- `sentences.json`: the 216 sentences, written by Vesper. Nobody on the analysis side had read them when this was registered.
- `run.py`: the only step that needs a GPU. `HF_HUB_OFFLINE=0 python run.py --stage instruct --sentences sentences.json --out OUT`, then `base`, `sft` and `qwen` into the same folder. It runs offline unless told otherwise, it can be stopped and started again, and it loads the exact model versions in `REVISIONS`.
- `score.py --out OUT --sentences sentences.json`: gates, shares and 227.1, .2, .3, .8 and .9. CPU only.
- `checkers.py --out OUT --sentences sentences.json`: the four checkers, 227.5, .6 and .10. CPU only.
- `given/readers.py`: the two blind readers of the written replies, 227.4 and .7. It needs an OpenCode Go key and an Anthropic key.
- `test_all.py`: 22 checks on tiny random models built from the real configs. `simulate_h5b.py`: the simulation behind 227.6's odds.
- `given/`: the screens' code this grew from, and the script that checks the sentences without printing them.
