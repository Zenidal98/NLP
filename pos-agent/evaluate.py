"""Valutazione del PoS tagging, equivalente a Scorer.c del docente (accuracy globale e su parole sconosciute),
più accuracy per tag, matrice di confusione e confronto tra due sistemi sulle stesse frasi."""
from __future__ import annotations

from collections import Counter

from data_utils import Sentence, load_unknown_words


def evaluate(sents: list[Sentence], preds: dict[int, list[str]], unknown: set[str] | None = None) -> dict:
    """preds: idx frase -> lista di tag (stessa lunghezza dei token). Frasi senza predizione contano come errori."""
    unknown = load_unknown_words() if unknown is None else unknown
    ok = n = uok = un = 0
    per_tag: dict[str, Counter] = {}
    confusion: Counter = Counter()
    for s in sents:
        p = preds.get(s.idx)
        if p is None or len(p) != len(s.gold):
            p = ["<MISSING>"] * len(s.gold)
        for raw, g, q in zip(s.raw_tokens, s.gold, p):
            hit = g == q
            ok += hit
            n += 1
            c = per_tag.setdefault(g, Counter())
            c["tp" if hit else "fn"] += 1
            if not hit:
                confusion[(g, q)] += 1
                per_tag.setdefault(q, Counter())["fp"] += 1
            if raw in unknown:
                un += 1
                uok += hit
    f1 = {}
    for t, c in per_tag.items():
        prec = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
        rec = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
        f1[t] = {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                 "support": c["tp"] + c["fn"]}
    return {
        "tokens": n, "accuracy": 100 * ok / n,
        "unknown_tokens": un, "unknown_accuracy": 100 * uok / un if un else None,
        "macro_f1": 100 * sum(v["f1"] for v in f1.values() if v["support"]) / max(1, sum(1 for v in f1.values() if v["support"])),
        "per_tag": f1, "top_confusions": confusion.most_common(15),
    }


def compare(sents: list[Sentence], base: dict[int, list[str]], agent: dict[int, list[str]]) -> dict:
    """Confronto sugli stessi token: quanti errori corretti dall'agente e quanti tag giusti rovinati."""
    fixed = broken = both_wrong_changed = 0
    for s in sents:
        b, a = base.get(s.idx), agent.get(s.idx)
        if b is None or a is None or len(b) != len(s.gold) or len(a) != len(s.gold):
            continue
        for g, x, y in zip(s.gold, b, a):
            fixed += x != g and y == g
            broken += x == g and y != g
            both_wrong_changed += x != g and y != g and x != y
    return {"fixed_by_agent": fixed, "broken_by_agent": broken, "wrong_to_other_wrong": both_wrong_changed,
            "net_gain": fixed - broken}


def mcnemar(sents: list[Sentence], base: dict[int, list[str]], agent: dict[int, list[str]]) -> float:
    """p-value (test esatto binomiale a due code) sulle differenze base/agente: l'agente è davvero migliore?"""
    from math import comb
    b = c = 0
    for s in sents:
        x, y = base.get(s.idx), agent.get(s.idx)
        if x is None or y is None:
            continue
        for g, p, q in zip(s.gold, x, y):
            b += p != g and q == g
            c += p == g and q != g
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


if __name__ == "__main__":
    # Test: baseline "tag più frequente nel dev" sul test (atteso ~90.4% accuracy, vedi analisi dati)
    from collections import defaultdict
    from data_utils import load_split

    dev, test = load_split("DevSet"), load_split("TestSet")
    freq: dict[str, Counter] = defaultdict(Counter)
    for s in dev:
        for t, g in zip(s.tokens, s.gold):
            freq[t][g] += 1
    preds = {s.idx: [freq[t].most_common(1)[0][0] if t in freq else "NN" for t in s.tokens] for s in test}
    r = evaluate(test, preds)
    print(f"MFT baseline: accuracy {r['accuracy']:.2f}  unknown-words accuracy {r['unknown_accuracy']:.2f}  macro-F1 {r['macro_f1']:.2f}")
    print("confusioni più frequenti (gold, predetto):", r["top_confusions"][:5])
    perfect = {s.idx: s.gold for s in test}
    assert abs(evaluate(test, perfect)["accuracy"] - 100) < 1e-9 and mcnemar(test, perfect, perfect) == 1.0
    print("self-test ok")
