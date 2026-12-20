"""LLM finto per testare il grafo senza chiamate a pagamento.
Tagga col tag più frequente nel DevSet, a volte 'dimentica' un token (per testare retry e repair)
e il revisore corregge i token il cui tag non è mai stato visto per quella parola."""
from __future__ import annotations

import json
import random
import re

from langchain_core.messages import AIMessage

from data_utils import load_split


def _role(m):
    return m[0] if isinstance(m, tuple) else m.type


def _text(m):
    return m[1] if isinstance(m, tuple) else m.content


class _WithTools:
    """Finge un LLM con bind_tools: al primo passo chiede lookup_lexicon per i token sospetti, poi dice di aver finito."""
    def __init__(self, parent):
        self.p = parent

    def invoke(self, msgs):
        if any(_role(m) == "tool" for m in msgs):
            return AIMessage(content="Ho controllato le parole dubbie.")
        human = next(_text(m) for m in msgs if _role(m) == "human")
        rows = re.findall(r"^(\d+)\. (.*)\t(\S+)$", human, re.M)
        sus = [t for _, t, g in rows if t.lower() in self.p.lex and g not in self.p.lex[t.lower()]]
        if not sus:
            return AIMessage(content="Nessun dubbio.")
        return AIMessage(content="", tool_calls=[{"name": "lookup_lexicon", "args": {"words": sus}, "id": "call_1", "type": "tool_call"}])


class _Structured:
    def __init__(self, parent, schema):
        self.p, self.schema = parent, schema

    def invoke(self, msgs):
        from agent import Correction, Review, TaggedSentence, TagItem
        last_task = [_text(m) for m in msgs if _role(m) == "human"]
        if self.schema is TaggedSentence:
            text = next(m for m in reversed(last_task) if m.startswith("Annota"))
            toks = re.findall(r"^\d+\. (.*)$", text, re.M)
            retry = len(last_task) > len([m for m in last_task if m.startswith("Annota")])
            if not retry and self.p.rng.random() < 0.3 and len(toks) > 3:
                toks = toks[:2] + toks[3:]  # errore di allineamento simulato
            return TaggedSentence(items=[TagItem(token=t, tag=self.p.mft(t)) for t in toks])
        if self.schema is Review:
            rows = re.findall(r"^(\d+)\. (.*)\t(\S+)$", next(m for m in last_task if m.startswith("Frase annotata")), re.M)
            # se ci sono risultati di tool, il revisore finto li "legge"; altrimenti usa il lessico direttamente
            seen = {}
            for m in msgs:
                if _role(m) == "tool":
                    try:
                        seen.update(json.loads(_text(m)))
                    except ValueError:
                        pass
            tool_mode = any(_role(m) == "tool" for m in msgs)
            corr = []
            for i, t, g in rows:
                tags = seen.get(t) if tool_mode else (dict(self.p.lex[t.lower()]) if t.lower() in self.p.lex else None)
                if isinstance(tags, dict) and tags and g not in tags:
                    corr.append(Correction(index=int(i), tag=max(tags, key=tags.get), reason="lessico"))
            return Review(corrections=corr)
        raise ValueError(self.schema)


class FakeLLM:
    def __init__(self, seed: int = 0):
        from agent import build_lexicon
        self.lex = build_lexicon(load_split("DevSet"))
        self.rng = random.Random(seed)

    def mft(self, t: str) -> str:
        c = self.lex.get(t.lower())
        if c:
            # di proposito usa il secondo tag più frequente nel 10% dei casi, così il revisore ha qualcosa da fare
            if len(c) > 1 and self.rng.random() < 0.1:
                return "NN" if c.most_common(1)[0][0] != "NN" else "ADJ"
            return c.most_common(1)[0][0]
        return "NN_P" if t[:1].isupper() else "NN"

    def bind_tools(self, tools, **_):
        return _WithTools(self)

    def with_structured_output(self, schema, **_):
        return _Structured(self, schema)
