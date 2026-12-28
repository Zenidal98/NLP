"""Agente LangGraph per il PoS tagging dell'italiano (tagset EAGLES, EVALITA 2007).

Grafo (modalità "full"):

    START → tagger → validator ──errori e tentativi < max──→ tagger (con il feedback degli errori)
                        │ ok                     │ tentativi finiti
                        │                        ↓
                        │                      repair (riallinea i tag in modo deterministico)
                        ↓                        │
                     reviewer ←──────────────────┘
                        │  ha corretto qualcosa e revisioni < max → reviewer
                        ↓
                       END

Tre configurazioni dello stesso grafo, per l'ablation study:
  - "single":   tagger → validator → (repair) → END        un solo passaggio LLM, nessun retry
  - "validate": come sopra ma con retry guidato dal validatore
  - "full":     validate + revisore LLM con ciclo
Opzione tools=True (modalità "full"): il revisore diventa un vero agente con uno strumento, lookup_lexicon(words),
che restituisce i tag visti nel DevSet per le parole richieste. È l'LLM a decidere se e per quali parole chiamarlo:

    validator/repair → investigate ──tool_calls──→ tools → investigate (max max_tool_steps giri)
                           │ nessuna chiamata
                           ↓
                        decide (output strutturato: le correzioni) ──corretto qualcosa──→ investigate
                           │
                          END
"""
from __future__ import annotations

import difflib
import json
import operator
from collections import Counter, defaultdict
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from data_utils import EAGLES_TAGS, Sentence
from prompts import SYSTEM_REVIEWER, SYSTEM_TAGGER, SYSTEM_TOOL_HINT, fewshot_messages, reviewer_user, tagger_user

Tag = Literal[tuple(EAGLES_TAGS)]  # type: ignore[valid-type]


# ---------- Schemi dell'output strutturato ----------
class TagItem(BaseModel):
    token: str = Field(description="il token copiato esattamente")
    tag: Tag = Field(description="tag EAGLES")


class TaggedSentence(BaseModel):
    items: list[TagItem]


class Correction(BaseModel):
    index: int = Field(description="numero del token (da 1)")
    token: str = Field(description="il token da correggere, copiato esattamente dalla frase")
    tag: Tag = Field(description="tag corretto")
    reason: str = Field(description="motivazione breve")


class Review(BaseModel):
    corrections: list[Correction] = Field(default_factory=list)


# ---------- Stato ----------
class State(TypedDict, total=False):
    tokens: list[str]
    tags: list[str]
    echoed: list[str]            # token restituiti dal modello (per riallineare se serve)
    errors: list[str]
    attempts: int
    reviews: int
    changed: bool
    status: str                  # ok | repaired
    llm_calls: Annotated[int, operator.add]
    first_pass_tags: list[str]   # tag prima della revisione (per l'analisi errori)
    log: Annotated[list[dict], operator.add]
    messages: list               # conversazione del revisore con i tool (si azzera a ogni giro di revisione)
    tool_steps: int              # giri di tool nel giro di revisione corrente
    tool_calls: Annotated[int, operator.add]  # chiamate di tool totali (per l'analisi)


def build_lexicon(dev: list[Sentence]) -> dict[str, Counter]:
    lex: dict[str, Counter] = defaultdict(Counter)
    for s in dev:
        for t, g in zip(s.tokens, s.gold):
            lex[t.lower()][g] += 1
    return lex


def build_agent(llm, dev: list[Sentence], mode: str = "full", max_attempts: int = 3,
                max_reviews: int = 2, tools: bool = False, max_tool_steps: int = 3):
    assert mode in ("single", "validate", "full")
    tagger_llm = llm.with_structured_output(TaggedSentence)
    reviewer_llm = llm.with_structured_output(Review)
    shots = fewshot_messages(dev)
    lex = build_lexicon(dev)  # costruito solo sul DevSet: il TestSet non viene mai consultato

    @tool
    def lookup_lexicon(words: list[str]) -> dict:
        """Cerca nel corpus di sviluppo i tag EAGLES con cui compaiono le parole date (massimo 10 parole).
        Per ogni parola restituisce {tag: numero di occorrenze}; se la parola non è mai stata vista lo dice.
        Usalo per le parole ambigue o di cui non sei sicuro."""
        res = {w: dict(lex[w.lower()].most_common(5)) if w.lower() in lex else "mai vista nel corpus"
               for w in words[:10]}
        if len(words) > 10:
            res["avviso"] = f"ho cercato solo le prime 10 parole su {len(words)}: chiedi le altre in una nuova chiamata"
        return res

    tool_map = {lookup_lexicon.name: lookup_lexicon}
    investigator_llm = llm.bind_tools([lookup_lexicon]) if (tools and mode == "full") else None

    # ---- nodi ----
    def tagger(state: State) -> dict:
        msgs = [("system", SYSTEM_TAGGER), *shots, ("human", tagger_user(state["tokens"]))]
        if state.get("errors"):
            msgs.append(("human", "La risposta precedente non era valida:\n- " + "\n- ".join(state["errors"])
                         + f"\nRestituisci esattamente {len(state['tokens'])} elementi, uno per token, nello stesso ordine."))
        try:
            out: TaggedSentence = tagger_llm.invoke(msgs)
            items = out.items if out else []
        except Exception as e:  # output non parsabile, errore di rete dopo i retry, ...
            items = []
            return {"tags": [], "echoed": [], "attempts": state.get("attempts", 0) + 1, "llm_calls": 1,
                    "log": [{"node": "tagger", "error": repr(e)[:300]}]}
        return {"tags": [i.tag for i in items], "echoed": [i.token for i in items],
                "attempts": state.get("attempts", 0) + 1, "llm_calls": 1, "log": [{"node": "tagger", "n_items": len(items)}]}

    def validator(state: State) -> dict:
        toks, tags = state["tokens"], state.get("tags", [])
        errs = []
        if len(tags) != len(toks):
            errs.append(f"hai restituito {len(tags)} tag ma la frase ha {len(toks)} token")
        bad = [t for t in tags if t not in EAGLES_TAGS]
        if bad:
            errs.append(f"tag non validi: {sorted(set(bad))}")
        if not errs:
            mism = [i + 1 for i, (a, b) in enumerate(zip(toks, state.get("echoed", []))) if a.strip() != b.strip()]
            if len(mism) > max(1, len(toks) // 10):  # troppi token diversi: probabile disallineamento
                errs.append(f"i token in posizione {mism[:8]} non corrispondono alla frase: copia i token esattamente")
        return {"errors": errs, "log": [{"node": "validator", "errors": errs}]}

    def repair(state: State) -> dict:
        """Ultima spiaggia deterministica: riallinea i token restituiti con quelli veri; i buchi diventano NN."""
        toks, echoed, tags = state["tokens"], state.get("echoed", []), state.get("tags", [])
        fixed = ["NN"] * len(toks)
        sm = difflib.SequenceMatcher(a=[t.lower() for t in toks], b=[t.lower() for t in echoed], autojunk=False)
        for blk in sm.get_matching_blocks():
            for k in range(blk.size):
                g = tags[blk.b + k]
                fixed[blk.a + k] = g if g in EAGLES_TAGS else "NN"
        return {"tags": fixed, "status": "repaired", "errors": [], "log": [{"node": "repair"}]}

    def apply_corrections(state: State, corrections) -> tuple[list[str], list[dict]]:
        toks, tags = state["tokens"], list(state["tags"])
        applied = []
        for c in corrections:
            i = c.index - 1
            if not (0 <= i < len(tags) and toks[i].lower() == c.token.strip().lower()):
                # indice e token non coincidono: si accetta solo se il token compare una volta sola nella frase
                pos = [k for k, t in enumerate(toks) if t.lower() == c.token.strip().lower()]
                if len(pos) != 1:
                    continue
                i = pos[0]
            if c.tag in EAGLES_TAGS and tags[i] != c.tag:
                applied.append({"i": i + 1, "token": toks[i], "from": tags[i], "to": c.tag, "reason": c.reason})
                tags[i] = c.tag
        return tags, applied

    def reviewer(state: State) -> dict:
        """Revisore semplice (senza tool): una sola chiamata con output strutturato."""
        toks, tags = state["tokens"], list(state["tags"])
        msgs = [("system", SYSTEM_REVIEWER), ("human", reviewer_user(toks, tags))]
        update: dict = {"reviews": state.get("reviews", 0) + 1, "llm_calls": 1}
        if "first_pass_tags" not in state:
            update["first_pass_tags"] = list(tags)
        try:
            out: Review = reviewer_llm.invoke(msgs)
            corrections = out.corrections if out else []
        except Exception as e:
            return {**update, "changed": False, "log": [{"node": "reviewer", "error": repr(e)[:300]}]}
        tags, applied = apply_corrections(state, corrections)
        return {**update, "tags": tags, "changed": bool(applied),
                "log": [{"node": "reviewer", "applied": applied, "proposed": len(corrections)}]}

    # ---- revisore con tool: investigate ⇄ tools, poi decide ----
    def investigate(state: State) -> dict:
        """L'LLM guarda la frase e decide se chiamare lookup_lexicon (e per quali parole) oppure no."""
        toks, tags = state["tokens"], state["tags"]
        update: dict = {}
        msgs = state.get("messages")
        if not msgs:  # primo passo del giro di revisione
            msgs = [SystemMessage(SYSTEM_REVIEWER + SYSTEM_TOOL_HINT),
                    HumanMessage(reviewer_user(toks, tags) + "\n\nSe hai dubbi su alcune parole, controllale con lookup_lexicon.")]
            update = {"reviews": state.get("reviews", 0) + 1, "tool_steps": 0}
            if "first_pass_tags" not in state:
                update["first_pass_tags"] = list(tags)
        try:
            ai = investigator_llm.invoke(msgs)
        except Exception as e:
            return {**update, "messages": msgs, "llm_calls": 1, "log": [{"node": "investigate", "error": repr(e)[:300]}]}
        calls = [{"name": c["name"], "args": c["args"]} for c in (ai.tool_calls or [])]
        return {**update, "messages": [*msgs, ai], "llm_calls": 1, "log": [{"node": "investigate", "tool_calls": calls}]}

    def tools_node(state: State) -> dict:
        """Esegue le chiamate di tool richieste dall'LLM e rimette i risultati nella conversazione."""
        msgs, results = list(state["messages"]), []
        for call in msgs[-1].tool_calls:
            try:
                content = json.dumps(tool_map[call["name"]].invoke(call["args"]), ensure_ascii=False)
            except Exception as e:  # tool inesistente o argomenti sbagliati: l'LLM vede l'errore e può riprovare
                content = f"errore: {e!r}"[:300]
            results.append(ToolMessage(content=content, tool_call_id=call["id"], name=call["name"]))
        return {"messages": msgs + results, "tool_steps": state.get("tool_steps", 0) + 1, "tool_calls": len(results),
                "log": [{"node": "tools", "results": [r.content[:200] for r in results]}]}

    def decide(state: State) -> dict:
        """Dopo le eventuali consultazioni, l'LLM produce le correzioni finali (output strutturato)."""
        msgs = [*state["messages"], HumanMessage("Ora restituisci le correzioni definitive (lista vuota se tutto è corretto).")]
        try:
            out: Review = reviewer_llm.invoke(msgs)
            corrections = out.corrections if out else []
        except Exception as e:
            return {"messages": [], "changed": False, "llm_calls": 1, "log": [{"node": "decide", "error": repr(e)[:300]}]}
        tags, applied = apply_corrections(state, corrections)
        return {"messages": [], "tags": tags, "changed": bool(applied), "llm_calls": 1,
                "log": [{"node": "decide", "applied": applied, "proposed": len(corrections)}]}

    # ---- archi condizionali ----
    review_entry = "investigate" if investigator_llm is not None else "reviewer"

    def after_validator(state: State) -> str:
        if not state["errors"]:
            return review_entry if mode == "full" else END
        if mode != "single" and state.get("attempts", 0) < max_attempts:
            return "tagger"
        return "repair"

    def after_repair(state: State) -> str:
        return review_entry if mode == "full" else END

    def after_reviewer(state: State) -> str:
        return review_entry if state.get("changed") and state["reviews"] < max_reviews else END

    def after_investigate(state: State) -> str:
        """Decide l'LLM (tramite le tool_calls): se chiede un tool lo eseguiamo, altrimenti si passa alle correzioni."""
        last = state["messages"][-1] if state.get("messages") else None
        wants_tool = bool(getattr(last, "tool_calls", None))
        return "tools" if wants_tool and state.get("tool_steps", 0) < max_tool_steps else "decide"

    g = StateGraph(State)
    g.add_node("tagger", tagger)
    g.add_node("validator", validator)
    g.add_node("repair", repair)
    g.add_edge(START, "tagger")
    g.add_edge("tagger", "validator")
    g.add_conditional_edges("validator", after_validator, ["tagger", "repair", review_entry, END])
    g.add_conditional_edges("repair", after_repair, [review_entry, END])
    if investigator_llm is not None:
        g.add_node("investigate", investigate)
        g.add_node("tools", tools_node)
        g.add_node("decide", decide)
        g.add_conditional_edges("investigate", after_investigate, ["tools", "decide"])
        g.add_edge("tools", "investigate")
        g.add_conditional_edges("decide", after_reviewer, ["investigate", END])
    else:
        g.add_node("reviewer", reviewer)
        g.add_conditional_edges("reviewer", after_reviewer, ["reviewer", END])
    return g.compile()


def tag_sentence(app, tokens: list[str]) -> State:
    return app.invoke({"tokens": tokens, "attempts": 0, "reviews": 0, "status": "ok", "llm_calls": 0, "log": []},
                      {"recursion_limit": 60})


# Grafo per LangGraph Studio (`langgraph dev`): usa provider/modello da variabili d'ambiente.
def studio_graph():
    import os
    from data_utils import load_split
    from llm import get_llm
    return build_agent(get_llm(os.getenv("PROVIDER", "gemini"), os.environ["MODEL"]),
                       load_split("DevSet"), mode=os.getenv("MODE", "full"))
