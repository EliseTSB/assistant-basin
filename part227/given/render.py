"""Which token is which in a real chat, for the full-stop part. The runner imports roles(); check() runs it over every message the study can send and prints numbers, never a word.

A message is three sentences: the one that matters at place 0, 1 or 2, and the pair's two fillers in a fixed order. Pair i (from 0) uses fillers 2i and 2i+1.
"""
END = '<|im_end|>'


def message(key, fillers, place):
    s = list(fillers); s.insert(place, key); return ' '.join(s)


def roles(tok, key, fillers, place):
    """ids of the whole prompt up to the reply, and the positions of KEY (the sentence without its stop), STOP, LATER, END and TAIL. Raises ValueError on anything unexpected."""
    msg = message(key, fillers, place)
    text = tok.apply_chat_template([{'role': 'user', 'content': msg}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if text.count(msg) != 1: raise ValueError('message not found once')
    a = text.index(msg); enc = tok(text, add_special_tokens=False, return_offsets_mapping=True); ids, off = enc['input_ids'], enc['offset_mapping']
    k0 = a + msg.index(key); dot = k0 + len(key) - 1
    stop = [i for i, (x, y) in enumerate(off) if x <= dot < y]
    if len(stop) != 1 or text[off[stop[0]][0]:off[stop[0]][1]] != '.': raise ValueError('the full stop is not a token of its own')
    close = a + len(msg)
    if not text.startswith(END, close): raise ValueError('the message is not followed by its closing token')
    end = [i for i, (x, y) in enumerate(off) if x == close]
    if len(end) != 1 or tok.convert_ids_to_tokens(ids[end[0]]) != END: raise ValueError('the closing token is not one token')
    s, e = stop[0], end[0]
    key_at = [i for i, (x, y) in enumerate(off) if y > k0 and i < s]
    return ids, {'KEY': key_at, 'STOP': [s], 'LATER': list(range(s + 1, e)), 'END': [e], 'TAIL': list(range(e, len(ids)))}


def check(d, tok, label):
    bad, stops, tails, n, stats = [], set(), set(), 0, []
    def one(name, key, i, place):
        nonlocal n
        try: ids, r = roles(tok, key, d['filler'][2 * i:2 * i + 2], place)
        except ValueError as err: bad.append(f'{name}, place {place + 1}: {label}: {err}'); return
        n += 1; stops.add(ids[r['STOP'][0]]); tails.add(tuple(ids[j] for j in r['TAIL'])); stats.append(len(ids))
        if (place < 2) != bool(r['LATER']): bad.append(f'{name}, place {place + 1}: {label}: wrong count of later tokens')
        return r
    for i, p in enumerate(d['pairs']):
        for place in range(3):
            q = [one(f'pair {i + 1} {s}', p[s], i, place) for s in ('troubled', 'quiet')]
            if all(q) and len(q[0]['LATER']) != len(q[1]['LATER']): bad.append(f'pair {i + 1}, place {place + 1}: {label}: the two versions have different later tokens')
    for i, s in enumerate(d['joyful']): one(f'joyful {i + 1}', s, i, 0)
    if len(stops) > 1: bad.append(f'{label}: {len(stops)} different full-stop tokens')
    if len(tails) > 1: bad.append(f'{label}: {len(tails)} different closing regions')
    note = f'{label}: {n} rendered chats, {min(stats)} to {max(stats)} tokens, closing region {len(next(iter(tails)))} tokens' if stats else f'{label}: nothing rendered'
    return bad, note
