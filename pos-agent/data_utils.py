"""Caricamento dei dati EVALITA 2007 (PoS tagging) per il progetto LangGraph.

Formato dei file: un token per riga, "token<TAB>tag", niente righe vuote.
I confini di frase non sono espliciti: si ricavano dal tag P_EOS del tagset EAGLES.
I file EAGLES e DISTRIB sono allineati token per token (verificato).
Le lettere accentate sono codificate come entità HTML (&egrave; ...) e vanno decodificate.
"""
from __future__ import annotations

import html
import random
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).parent / "data"

EAGLES_TAGS = [
    "ADJ", "ADJ_DIM", "ADJ_IES", "ADJ_IND", "ADJ_NUM", "ADJ_POS", "ADV", "ART",
    "CONJ_C", "CONJ_S", "C_NUM", "INT", "NN", "NN_P", "NULL", "PREP", "PREP_A",
    "PRON_DIM", "PRON_IES", "PRON_IND", "PRON_PER", "PRON_POS", "PRON_REL",
    "P_APO", "P_EOS", "P_OTH", "V_AVERE", "V_CLIT", "V_ESSERE", "V_GVRB",
    "V_MOD", "V_PP",
]
DISTRIB_TAGS = [
    "ADJ", "ADV", "ARG_DET", "ARG_PREP", "COORD", "ENTITIES", "N", "NULL",
    "PREP_NA", "PREP_POLI", "PREP_VA", "PUNT", "REL", "SUB_ADJ", "SUB_ARG", "V",
]


@dataclass
class Sentence:
    idx: int
    tokens: list[str]        # già decodificati (è, perché, ...)
    gold: list[str]          # tag del tagset scelto
    raw_tokens: list[str]    # come nel file originale (serve per la lista parole sconosciute)


def _read(path: Path) -> list[tuple[str, str]]:
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        tok, tag = line.split("\t")
        rows.append((tok, tag))
    return rows


def load_split(split: str = "TestSet", tagset: str = "EAGLES") -> list[Sentence]:
    """split: 'DevSet' | 'TestSet'; tagset: 'EAGLES' | 'DISTRIB'."""
    eagles = _read(DATA / f"{split}_EAGLES.txt")
    rows = eagles if tagset == "EAGLES" else _read(DATA / f"{split}_{tagset}.txt")
    assert len(rows) == len(eagles) and all(a[0] == b[0] for a, b in zip(rows, eagles)), "file non allineati"

    sents: list[Sentence] = []
    toks: list[tuple[str, str]] = []
    for (raw, gold), (_, e_tag) in zip(rows, eagles):
        toks.append((raw, gold))
        if e_tag == "P_EOS":
            sents.append(_make(len(sents), toks))
            toks = []
    if toks:
        sents.append(_make(len(sents), toks))
    return sents


def _make(idx: int, toks: list[tuple[str, str]]) -> Sentence:
    return Sentence(idx, [html.unescape(t) for t, _ in toks], [g for _, g in toks], [t for t, _ in toks])


def load_unknown_words() -> set[str]:
    """Parole del test non viste nel training EVALITA (nella forma originale, con entità HTML)."""
    return {l.strip() for l in (DATA / "UnknownWordsEVALITA07").read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()}


def sample(sents: list[Sentence], n: int, seed: int = 0, max_len: int | None = None) -> list[Sentence]:
    """Campione riproducibile (utile per i primi debug: 20 -> 100 -> 500 frasi)."""
    pool = [s for s in sents if max_len is None or len(s.tokens) <= max_len]
    return random.Random(seed).sample(pool, min(n, len(pool)))


if __name__ == "__main__":
    for tagset in ("EAGLES", "DISTRIB"):
        for split in ("DevSet", "TestSet"):
            s = load_split(split, tagset)
            n = sum(len(x.tokens) for x in s)
            print(f"{split:8s} {tagset:8s} {len(s):5d} frasi {n:7d} token")
    ex = load_split("TestSet")[0]
    print(list(zip(ex.tokens, ex.gold))[:8])
