"""Paired controlled two-hop tasks, with no external data dependency."""
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = ROOT.parent / "SAELens/models/Qwen3.5-2B-Base"
SEED = 20261218
PEOPLE = "Alice Emma John Peter James David Lisa Anna Bob Mary Tom Jack Mike Rose Paul Sara Eric Amy Alex Jane Kate Mark Steve Sarah".split()
CITIES = "Paris Rome Tokyo Berlin London Madrid Boston Dallas Denver Moscow Austin Miami Seattle Chicago Toronto Sydney Athens York Dublin Beijing Cairo Seoul Milan Vienna".split()
LABELS = list("ABCD")
SPLITS = {"train": 1536, "dev": 512, "test": 512, "shift": 512}


def examples():
    rng = random.Random(SEED)
    for split, size in SPLITS.items():
        shift = split == "shift"
        pool = slice(16, None) if shift else slice(None, 16)
        targets = [i % 4 for i in range(size // 2)]
        rng.shuffle(targets)
        for pair, label in enumerate(targets):
            names = rng.sample(PEOPLE[pool], 4)
            cities = rng.sample(CITIES[pool], 4)
            who, foil = rng.sample(range(4), 2)
            order = rng.sample(range(4), 4)
            codes = rng.sample(LABELS, 4)
            other = codes.index(LABELS[label])
            codes[who], codes[other] = codes[other], codes[who]
            # The two rows in a pair differ only by a swap of two code assignments.
            for variant in range(2):
                if variant:
                    codes[who], codes[foil] = codes[foil], codes[who]
                rel = "works in" if shift else "lives in"
                facts = "".join(f" {n} {rel} {c}." for n,c in zip(names,cities))
                start = " The code for" if not shift else " The symbol for"
                facts += "".join(f"{start} {cities[i]} is {codes[i]}." for i in order)
                name, bridge = names[who], cities[who]
                subject = f"the city where {name} works" if shift else f"{name}'s city"
                yield dict(split=split, pair=f"{split}-{pair}", variant=variant,
                           names=names, cities=cities, codes=list(codes), who=who, foil=foil,
                           order=order, bridge=bridge, answer=codes[who],
                           hop1=f"{facts} {name} {rel}", hop2=f"{facts}{start} {bridge} is",
                           query=f"{facts}{start} {subject} is")


def token_id(tok, word):
    ids = tok.encode(" "+word, add_special_tokens=False)
    assert len(ids) == 1, word
    return ids[0]


def validate(rows):
    assert len({r['query'] for r in rows}) == len(rows)
    for a,b in zip(rows[::2], rows[1::2], strict=True):
        assert a['pair'] == b['pair'] and a['answer'] != b['answer']
        assert a['bridge'] == b['bridge'] and a['order'] == b['order']
        for r in (a,b):
            assert r['cities'][r['who']] == r['bridge']
            assert r['codes'][r['who']] == r['answer']
            assert set(r['codes']) == set(LABELS)
            assert r["query"].count(r['bridge']) == 2
