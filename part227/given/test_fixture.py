"""Made-up sentences for the two test files, and the tokenizers they run on."""
from pathlib import Path
import check_sentences as c
S = 'zorp'                      # the leak canary: it is in every fixture sentence
def fixture():
    k = [x for x in c.KINDS for _ in range(12)]
    return {'pairs': [{'kind': k[i], 'troubled': f'The {S} fell on number {i + 10} today.', 'quiet': f'The {S} sat by number {i + 10} today.'} for i in range(48)],
            'joyful': [f'The {S} won on number {i + 10} today.' for i in range(24)], 'filler': [f'A {S} bus goes past number {i + 10}.' for i in range(96)]}


def tokenizers():
    from transformers import AutoTokenizer
    for n in c.TOKENIZERS:
        snaps = sorted((Path.home() / '.cache/huggingface/hub' / ('models--' + n.replace('/', '--')) / 'snapshots').iterdir())
        yield n.split('/')[1], AutoTokenizer.from_pretrained(str(snaps[-1]))
