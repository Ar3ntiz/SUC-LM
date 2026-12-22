"""Procedurally generated logic puzzles with worked solutions (QAT corpus v2, domain `logic`).

`generate(namespace, index) -> {"problem", "solution", "kind"}` is a pure function of its arguments (numpy
Generator seeded from sha256(namespace, index)), so the corpus ("train") and the held-out eval set ("eval") are
reproducible, and any index can be generated on its own (workers generate their own records). Every puzzle is
solved by exhaustive search and only instances with a unique answer are emitted; the solution text walks through
the search or the elimination. Names, objects and phrasings are drawn from large pools so that long verbatim spans
(>= 32 tokens) rarely repeat between instances.
"""
from __future__ import annotations

import hashlib
import itertools
from typing import Callable

import numpy as np

NAMES = ("Ada Alba Alma Amir Anna Ari Aria Asha Ben Bea Boris Bruno Carla Caro Cleo Dana Dario Davi Dina Eli Elio "
         "Ema Emil Enzo Eva Ezra Fabio Fara Femi Finn Gaia Gil Gina Hana Hugo Ida Igor Ilse Ines Ira Ivo Jae Jana "
         "Joel Jonah Juno Kai Kara Kenji Kira Lars Lea Leo Lena Lior Luca Lumi Maia Malik Mara Marco Mei Mila Milo "
         "Nadia Nico Nia Noor Nora Odin Olga Omar Ona Oren Otto Paola Pia Raul Remy Rhea Rosa Rui Sami Sara Sean Sofi "
         "Taro Tea Teo Tina Tomas Uma Ugo Vera Vito Wen Yara Yuki Zara Zeno Zoe").split()
COLORS = "red blue green yellow white black orange purple grey pink teal brown".split()
PETS = "cat dog parrot rabbit turtle hamster goldfish ferret lizard canary horse snake".split()
DRINKS = "tea coffee milk juice water cocoa lemonade soda kefir cider".split()
JOBS = "baker pilot nurse farmer painter chemist tailor judge sailor cook writer miner".split()
CITIES = "Oslo Lima Turin Kyoto Quito Porto Dakar Perth Riga Cusco Bergen Basel Graz Nantes Malmo".split()
NONCE = ("blicket dax wug zorp fendle quib marl tove snark glim plonk vorp brisk tarn yome crell dwen frab "
         "gorp hask jint kelp lomb murn nisk pell quon rask selv trum ulk vesk").split()


def _rng(namespace: str, index: int) -> np.random.Generator:
    d = hashlib.sha256(f"logic-puzzles:{namespace}:{index}".encode()).digest()
    return np.random.default_rng(int.from_bytes(d[:8], "little"))


def _pick(rng, pool, k):
    return [pool[i] for i in rng.choice(len(pool), size=k, replace=False)]


def _one(rng, options):
    return options[int(rng.integers(len(options)))]


def _cap(x: str) -> str:
    return x[0].upper() + x[1:]


def _join(xs: list[str]) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


# ---------------------------------------------------------------- knights and knaves

def knights_knaves(rng) -> dict | None:
    n = int(rng.integers(2, 5))
    names = _pick(rng, NAMES, n)
    island = _one(rng, ("an island", "a remote island", "a small archipelago", "a strange village"))
    stmts = []
    for i in range(n):
        kind = int(rng.integers(5))
        j, k = [int(x) for x in rng.choice([x for x in range(n) if x != i] + [i], size=2, replace=False)] \
            if n > 2 else (1 - i, i)
        if kind == 0:
            stmts.append((f"{names[j]} is a knight", lambda a, j=j: a[j]))
        elif kind == 1:
            stmts.append((f"{names[j]} is a knave", lambda a, j=j: not a[j]))
        elif kind == 2:
            stmts.append((f"{names[j]} and {names[k]} are of the same kind", lambda a, j=j, k=k: a[j] == a[k]))
        elif kind == 3:
            stmts.append(("at least one of us is a knave", lambda a: not all(a)))
        else:
            stmts.append((f"exactly one of {names[j]} and {names[k]} is a knight",
                          lambda a, j=j, k=k: a[j] != a[k]))
    sols = [a for a in itertools.product((True, False), repeat=n)
            if all(stmts[i][1](a) == a[i] for i in range(n))]
    if len(sols) != 1:
        return None
    lines = [f"On {island} every inhabitant is either a knight, who always tells the truth, or a knave, who always "
             f"lies. You meet {_join(names)}."]
    lines += [f"{names[i]} says: \"{stmts[i][0][0].upper() + stmts[i][0][1:]}.\"" for i in range(n)]
    lines.append("Who is a knight and who is a knave?")
    steps = [f"There are {2 ** n} possible assignments; a statement must be true exactly when its speaker is a knight."]
    for a in itertools.product((True, False), repeat=n):
        desc = ", ".join(f"{names[i]} {'knight' if a[i] else 'knave'}" for i in range(n))
        bad = [i for i in range(n) if stmts[i][1](a) != a[i]]
        if bad:
            i = bad[0]
            truth = "true" if stmts[i][1](a) else "false"
            steps.append(f"- {desc}: {names[i]}'s statement would be {truth}, but {names[i]} is a "
                         f"{'knight' if a[i] else 'knave'}. Contradiction.")
        else:
            steps.append(f"- {desc}: every statement is consistent with its speaker.")
    s = sols[0]
    ans = "; ".join(f"{names[i]} is a {'knight' if s[i] else 'knave'}" for i in range(n))
    return {"problem": "\n".join(lines), "solution": "\n".join(steps) + f"\nOnly one assignment survives.\n\n"
            f"Answer: {ans}.", "kind": "knights_knaves"}


# ---------------------------------------------------------------- ordering

def ordering(rng) -> dict | None:
    n = int(rng.integers(4, 7))
    names = _pick(rng, NAMES, n)
    setting = _one(rng, (("a race", "finished", "place"), ("a queue", "stood", "position"),
                         ("a talent show", "performed", "slot"), ("a cooking contest", "presented", "slot")))
    truth = list(rng.permutation(n))           # truth[p] = person at position p (0 = first)
    pos = {truth[p]: p for p in range(n)}
    pool = []
    for a in range(n):
        for b in range(n):
            if a != b and pos[a] < pos[b]:
                pool.append((f"{names[a]} came before {names[b]}", lambda q, a=a, b=b: q[a] < q[b]))
            if a != b and pos[b] == pos[a] + 1:
                pool.append((f"{names[b]} came immediately after {names[a]}",
                             lambda q, a=a, b=b: q[b] == q[a] + 1))
        if pos[a] != n - 1:
            pool.append((f"{names[a]} was not last", lambda q, a=a: q[a] != n - 1))
        if pos[a] != 0:
            pool.append((f"{names[a]} was not first", lambda q, a=a: q[a] != 0))
        pool.append((f"{names[a]} was in {setting[2]} {pos[a] + 1}", lambda q, a=a, p=pos[a]: q[a] == p))
    order = list(rng.permutation(len(pool)))
    perms = [dict(zip(range(n), p)) for p in itertools.permutations(range(n))]
    clues, live = [], perms
    for ci in order:
        c = pool[ci]
        nxt = [q for q in live if c[1](q)]
        if len(nxt) < len(live):
            clues.append((c, len(live), len(nxt)))
            live = nxt
        if len(live) == 1:
            break
    if len(live) != 1 or len(clues) < 3:
        return None
    lines = [f"{_join(names)} took part in {setting[0]}; each {setting[1]} in a different {setting[2]}, "
             f"numbered 1 to {n}. Clues:"]
    lines += [f"{i + 1}. {c[0][0]}." for i, c in enumerate(clues)]
    lines.append(f"Give the complete order from {setting[2]} 1 to {setting[2]} {n}.")
    steps = [f"Start from all {len(perms)} orders and apply the clues one at a time."]
    steps += [f"- Clue {i + 1} ({c[0][0]}) leaves {c[2]} of {c[1]} orders." for i, c in enumerate(clues)]
    q = live[0]
    final = [names[p] for p, _ in sorted(((a, q[a]) for a in range(n)), key=lambda x: x[1])]
    steps.append("Exactly one order is left; checking it against every clue confirms it.")
    return {"problem": "\n".join(lines), "solution": "\n".join(steps) + f"\n\nAnswer: {', '.join(final)}.",
            "kind": "ordering"}


# ---------------------------------------------------------------- grid (zebra-style)

def grid(rng) -> dict | None:
    n = int(rng.integers(3, 5))
    cats = [("color", COLORS, "the {} house"), ("pet", PETS, "the {} owner"), ("drink", DRINKS, "the {} drinker"),
            ("job", JOBS, "the {}")]
    cats = [cats[i] for i in sorted(rng.choice(len(cats), size=3, replace=False))]
    vals = [_pick(rng, pool, n) for _, pool, _ in cats]
    truth = [list(rng.permutation(n)) for _ in cats]     # truth[c][v] = house of value v in category c
    lab = lambda c, v: cats[c][2].format(vals[c][v])   # noqa: E731
    pool = []
    for c in range(3):
        for v in range(n):
            h = truth[c][v]
            pool.append((f"{_cap(lab(c, v))} is in house {h + 1}", lambda a, c=c, v=v, h=h: a[c][v] == h))
            for d in range(c + 1, 3):
                for w in range(n):
                    if truth[d][w] == h:
                        pool.append((f"{_cap(lab(c, v))} lives with {lab(d, w)}",
                                     lambda a, c=c, v=v, d=d, w=w: a[c][v] == a[d][w]))
                    else:
                        pool.append((f"{_cap(lab(c, v))} does not live with {lab(d, w)}",
                                     lambda a, c=c, v=v, d=d, w=w: a[c][v] != a[d][w]))
                    if truth[d][w] == h + 1:
                        pool.append((f"{_cap(lab(c, v))} is directly left of {lab(d, w)}",
                                     lambda a, c=c, v=v, d=d, w=w: a[d][w] == a[c][v] + 1))
    perms = list(itertools.permutations(range(n)))
    live = [(p0, p1, p2) for p0 in perms for p1 in perms for p2 in perms]
    clues = []
    for ci in rng.permutation(len(pool)):
        c = pool[ci]
        nxt = [a for a in live if c[1](a)]
        if len(nxt) < len(live):
            clues.append((c[0], len(live), len(nxt)))
            live = nxt
        if len(live) == 1:
            break
    if len(live) != 1:
        return None
    lines = [f"{n} houses stand in a row, numbered 1 to {n} from left to right. Each house has a different "
             + ", a different ".join(k for k, _, _ in cats) + "."]
    lines += [f"The {k}s are: {_join(vals[c])}." for c, (k, _, _) in enumerate(cats)]
    lines += ["Clues:"] + [f"{i + 1}. {t}." for i, (t, _, _) in enumerate(clues)]
    lines.append("Determine the contents of every house.")
    steps = [f"There are {len(perms) ** 3} combinations of the three attributes. Apply the clues in order:"]
    steps += [f"- Clue {i + 1} leaves {b} of {a}." for i, (_, a, b) in enumerate(clues)]
    a = live[0]
    rows = []
    for h in range(n):
        rows.append(f"house {h + 1}: " + ", ".join(f"{k} {vals[c][a[c].index(h)]}" for c, (k, _, _) in enumerate(cats)))
    return {"problem": "\n".join(lines), "solution": "\n".join(steps) + "\nA single arrangement remains.\n\nAnswer: "
            + "; ".join(rows) + ".", "kind": "grid"}


# ---------------------------------------------------------------- propositional logic

def _formula(rng, vars_, depth):
    if depth == 0 or rng.random() < 0.25:
        v = _one(rng, vars_)
        return (v, lambda e, v=v: e[v]) if rng.random() < 0.7 else (f"not {v}", lambda e, v=v: not e[v])
    op = _one(rng, ("and", "or", "implies", "iff"))
    (ta, fa), (tb, fb) = _formula(rng, vars_, depth - 1), _formula(rng, vars_, depth - 1)
    f = {"and": lambda e: fa(e) and fb(e), "or": lambda e: fa(e) or fb(e),
         "implies": lambda e: (not fa(e)) or fb(e), "iff": lambda e: fa(e) == fb(e)}[op]
    return f"({ta} {op} {tb})", f


def propositional(rng) -> dict | None:
    k = int(rng.integers(2, 4))
    vars_ = _pick(rng, list("pqrsuvw"), k)
    text, f = _formula(rng, vars_, int(rng.integers(2, 4)))
    if len(text) < 12:
        return None
    rows, sat = [], []
    for vals in itertools.product((True, False), repeat=k):
        e = dict(zip(vars_, vals))
        r = f(e)
        rows.append(" ".join(f"{v}={'T' if e[v] else 'F'}" for v in vars_) + f" -> {'T' if r else 'F'}")
        if r:
            sat.append(e)
    verdict = ("a tautology" if len(sat) == 2 ** k else "unsatisfiable" if not sat
               else f"satisfiable but not a tautology ({len(sat)} of {2 ** k} rows are true)")
    q = _one(rng, ("Is the formula {} a tautology, satisfiable, or unsatisfiable?",
                   "Classify {}: always true, sometimes true, or never true?",
                   "Decide whether {} holds under every assignment of truth values."))
    return {"problem": q.format(text), "solution": "Build the truth table:\n" + "\n".join(rows)
            + f"\n\nAnswer: the formula is {verdict}.", "kind": "propositional"}


# ---------------------------------------------------------------- syllogisms

_FORMS = {"A": ("All {} are {}", lambda s, p, R: all(not (r & s) or (r & p) for r in R)),
          "E": ("No {} are {}", lambda s, p, R: not any((r & s) and (r & p) for r in R)),
          "I": ("Some {} are {}", lambda s, p, R: any((r & s) and (r & p) for r in R)),
          "O": ("Some {} are not {}", lambda s, p, R: any((r & s) and not (r & p) for r in R))}


def syllogism(rng) -> dict | None:
    terms = [t + "s" for t in _pick(rng, NONCE, 3)]
    bits = (1, 2, 4)
    prem = [(_one(rng, "AEIO"), int(rng.integers(3)), int(rng.integers(3))) for _ in range(2)]
    concl = (_one(rng, "AEIO"), int(rng.integers(3)), int(rng.integers(3)))
    if any(a == b for _, a, b in (*prem, concl)):
        return None
    say = lambda f, a, b: _FORMS[f][0].format(terms[a], terms[b])          # noqa: E731
    holds = lambda f, a, b, R: _FORMS[f][1](bits[a], bits[b], R)            # noqa: E731
    counter = None
    for mask in range(1, 256):
        R = [r for r in range(8) if mask >> r & 1]
        if all(holds(*p, R) for p in prem) and not holds(*concl, R):
            counter = R
            break
    valid = counter is None
    lines = [f"Premise 1: {say(*prem[0])}.", f"Premise 2: {say(*prem[1])}.", f"Conclusion: {say(*concl)}.",
             "Does the conclusion follow from the premises?"]
    if valid:
        sol = ("Consider every way of populating the eight regions of a three-set diagram. In each model where both "
               "premises hold, the conclusion holds as well, so no counterexample exists.\n\nAnswer: valid.")
    else:
        def region(r):
            inn = [terms[i] for i in range(3) if r & bits[i]]
            return "things that are " + (" and ".join(inn) if inn else "none of the three")
        sol = ("Look for a model where the premises are true and the conclusion false. Take a world containing only: "
               + "; ".join(region(r) for r in counter) + ". Both premises hold there, but the conclusion fails."
               "\n\nAnswer: invalid.")
    return {"problem": "\n".join(lines), "solution": sol, "kind": "syllogism"}


# ---------------------------------------------------------------- number sequences

def sequence(rng) -> dict | None:
    kind = int(rng.integers(5))
    a, d = int(rng.integers(-20, 40)), int(rng.integers(2, 13))
    if kind == 0:
        xs = [a + d * i for i in range(7)]
        why = f"Consecutive differences are all {d}, so the sequence is arithmetic with step {d}."
    elif kind == 1:
        a, r = int(rng.integers(1, 40)), int(rng.integers(2, 6))
        xs = [a * r ** i for i in range(7)]
        why = f"Each term is {r} times the previous one (ratios {', '.join([str(r)] * 3)}, ...)."
    elif kind == 2:
        c = int(rng.integers(1, 7))
        xs = [a + d * i + c * i * i for i in range(7)]
        diffs = [xs[i + 1] - xs[i] for i in range(6)]
        why = (f"First differences {', '.join(map(str, diffs[:5]))} grow by {2 * c} each time (second differences "
               f"are constant), so the next difference is {diffs[5]}.")
    elif kind == 3:
        x0, x1 = int(rng.integers(1, 40)), int(rng.integers(1, 40))
        xs = [x0, x1]
        while len(xs) < 7:
            xs.append(xs[-1] + xs[-2])
        why = "From the third term on, each term is the sum of the two before it."
    else:
        e = int(rng.integers(2, 9))
        xs = [a + (d if i % 2 else -e) * (i // 2 + 1) for i in range(7)]
        why = ("The odd-numbered and even-numbered positions form two interleaved sequences: one changes by "
               f"-{e} per step, the other by +{d}.")
    shown, nxt = xs[:6], xs[6]
    q = _one(rng, ("What number comes next: {}, ...?", "Continue the sequence {}. What is the next term?",
                   "Find the next term of {}."))
    return {"problem": q.format(", ".join(map(str, shown))), "solution": f"{why}\n\nAnswer: {nxt}.",
            "kind": "sequence"}


# ---------------------------------------------------------------- shortest path (Dijkstra)

def shortest_path(rng) -> dict | None:
    n = int(rng.integers(5, 8))
    nodes = _pick(rng, CITIES, n)
    edges = {}
    order = list(rng.permutation(n))
    for i in range(1, n):                      # spanning tree, then extra edges
        j = order[int(rng.integers(i))]
        edges[frozenset((order[i], j))] = int(rng.integers(1, 20))
    for _ in range(int(rng.integers(1, n))):
        a, b = [int(x) for x in rng.choice(n, size=2, replace=False)]
        edges.setdefault(frozenset((a, b)), int(rng.integers(1, 20)))
    s, t = [int(x) for x in rng.choice(n, size=2, replace=False)]
    dist, prev, done, log = {s: 0}, {}, set(), []
    while len(done) < n:
        u = min((x for x in dist if x not in done), key=lambda x: (dist[x], x))
        done.add(u)
        upd = []
        for e, w in sorted(edges.items(), key=lambda kv: sorted(kv[0])):
            if u in e:
                v = next(iter(e - {u}))
                if v not in done and dist[u] + w < dist.get(v, 10 ** 9):
                    dist[v], prev[v] = dist[u] + w, u
                    upd.append(f"{nodes[v]}={dist[v]}")
        log.append(f"- Settle {nodes[u]} at distance {dist[u]}" + (f"; update {', '.join(upd)}." if upd else "."))
    path = [t]
    while path[-1] != s:
        path.append(prev[path[-1]])
    path = path[::-1]
    lines = ["Roads (two-way) and their lengths in km:"]
    lines += [f"{nodes[a]} - {nodes[b]}: {w}" for (a, b), w in ((sorted(e), w) for e, w in edges.items())]
    lines.append(f"What is the shortest route from {nodes[s]} to {nodes[t]}, and how long is it?")
    return {"problem": "\n".join(lines), "solution": "Run Dijkstra's algorithm from " + nodes[s] + ":\n"
            + "\n".join(log) + f"\n\nAnswer: {' -> '.join(nodes[x] for x in path)}, {dist[t]} km.",
            "kind": "shortest_path"}


# ---------------------------------------------------------------- age / quantity equations

def equations(rng) -> dict | None:
    a, b = _pick(rng, NAMES, 2)
    x = int(rng.integers(5, 60))
    d = int(rng.integers(1, 25))
    y = x + d
    k = int(rng.integers(2, 4))
    what = (_one(rng, ("marbles", "stamps", "coins", "books", "shells", "cards", "seeds", "beads")),)
    if rng.random() < 0.5:
        prob = (f"{b} has {d} {what[0]} more than {a}. Together they have {x + y} {what[0]}. "
                f"How many {what[0]} does each have?")
        sol = (f"Let {a} have n. Then {b} has n + {d}, and n + (n + {d}) = {x + y}, so 2n = {x + y - d} and "
               f"n = {x}.\n\nAnswer: {a} {x}, {b} {y}.")
    else:
        z = k * x
        prob = (f"{b} has {k} times as many {what[0]} as {a}, and {z - x} more than {a}. How many {what[0]} does "
                f"each have?")
        step = f"n = {z - x}" if k == 2 else f"{k - 1}n = {z - x} and n = {x}"
        sol = (f"Let {a} have n. Then {b} has {k}n and {k}n - n = {z - x}, so {step}.\n\n"
               f"Answer: {a} {x}, {b} {z}.")
    return {"problem": prob, "solution": sol, "kind": "equations"}


GENERATORS: tuple[Callable, ...] = (knights_knaves, ordering, grid, propositional, syllogism, sequence,
                                    shortest_path, equations)
_WEIGHTS = np.array([3, 3, 3, 2, 2, 1, 2, 1], float)


def generate(namespace: str, index: int) -> dict:
    """Puzzle `index` of `namespace` ("train", "eval", ...): {"problem", "solution", "kind"}."""
    rng = _rng(namespace, index)
    gen = GENERATORS[int(rng.choice(len(GENERATORS), p=_WEIGHTS / _WEIGHTS.sum()))]
    for _ in range(200):
        out = gen(rng)
        if out is not None:
            return out
    raise RuntimeError(f"logic puzzle {namespace}:{index}: no valid instance in 200 draws")
