"""Prompt per il PoS tagging con il tagset EAGLES di EVALITA 2007.

Le definizioni sono ricavate dalle annotazioni del development set: alcune convenzioni
non sono ovvie (es. "stato" è V_ESSERE, "dovuto" è V_MOD, "anche" è CONJ_C) e vanno dette al modello.
Gli esempi few-shot vengono presi dal DevSet a runtime (mai dal TestSet), così i dati
del docente non finiscono dentro il codice.
"""
from __future__ import annotations

import json

from data_utils import Sentence

TAG_DEFINITIONS = """\
NN        nome comune (casa, anni, tempo; anche "po'" in "un po'")
NN_P      nome proprio, anche ogni parte di nomi composti (Italia, Sascia, "Di" e "Pietro" in "Di Pietro", "D'" in "D'Alema")
ADJ       aggettivo qualificativo (grande, nuovo, politico, ex, più quando modifica un nome)
ADJ_DIM   aggettivo dimostrativo davanti a un nome (questo libro, quel giorno, stesso)
ADJ_IND   aggettivo indefinito davanti a un nome (ogni, qualche, tutti i, altri, molti)
ADJ_NUM   numerale scritto in lettere, cardinale o ordinale (due, tre, prima, primo, cento, mila)
ADJ_POS   aggettivo possessivo (suo, mia, loro, nostro, proprio, altrui)
ADJ_IES   aggettivo interrogativo/esclamativo (che libro?, quali, quanti)
ART       articolo (il, la, un, l', gli, lo)
PREP      preposizione semplice e locuzioni preposizionali (di, a, in, per, con, da, tra, su, d', ad, contro, fino_a)
PREP_A    preposizione articolata (del, della, al, nel, dell', sul, dalla, davanti_al)
CONJ_C    congiunzione coordinante (e, ma, o, né, anche, quindi, però, infatti, dunque, tuttavia)
CONJ_S    congiunzione subordinante (che dichiarativo, se, quando, perché, dove, mentre, prima_di, anche_se)
ADV       avverbio (non, più, come, così, ancora, solo, mai, poi, già; "ci"/"c'" locativi come in "c'è")
PRON_PER  pronome personale, anche clitico (mi, si, lo, gli, ne, ci, lui, lei, loro, se in "se ne")
PRON_DIM  pronome dimostrativo usato da solo (quello, questo, ciò, coloro)
PRON_IND  pronome indefinito usato da solo (nessuno, qualcosa, uno, tutti, altro, niente)
PRON_REL  pronome relativo (che relativo, cui, chi, quale, quanto)
PRON_IES  pronome interrogativo/esclamativo (cosa?, chi?, che cosa)
PRON_POS  pronome possessivo usato da solo (il suo, i loro, senza nome dopo)
V_ESSERE  qualsiasi forma di "essere", compresi "stato/stata/stati" (è, sono, era, sarà, fosse, stato)
V_AVERE   qualsiasi forma di "avere" (ha, hanno, aveva, avrebbe, avuto)
V_MOD     verbi modali potere/dovere/volere in tutte le forme, compresi i participi (può, deve, vuole, dovuto, potuto)
V_PP      participio (passato o presente) di un verbo non essere/avere/modale (fatto, detto, messo, proveniente)
V_CLIT    verbo con clitico attaccato (farlo, darsi, andarsene, trattandosi)
V_GVRB    ogni altra forma verbale: forme finite, infiniti, gerundi (fare, dice, stava, mettendo)
C_NUM     numero scritto in cifre (10, 1997, '98)
INT       interiezione (oh, beh, mah, eh)
P_EOS     punteggiatura di fine frase (. ? !)
P_OTH     altra punteggiatura (, " : - ( ) ; ...)
P_APO     apostrofo isolato (')
NULL      elementi non linguistici o non classificabili (codice, formule, sigle senza senso, versi onomatopeici)"""

SYSTEM_TAGGER = f"""Sei un annotatore linguistico esperto di italiano. Assegni a ogni token di una frase \
la sua categoria grammaticale (Part-of-Speech) usando ESCLUSIVAMENTE questo tagset EAGLES:

{TAG_DEFINITIONS}

Regole:
- La frase è già divisa in token numerati: NON unire, dividere o modificare i token.
- Restituisci esattamente un elemento per ogni token, nello stesso ordine, copiando il token così com'è.
- Le espressioni con underscore (prima_di, da_parte_delle) sono un unico token.
- Decidi in base al contesto: "porta" può essere NN o V_GVRB, "che" può essere PRON_REL, CONJ_S, PRON_IES o ADJ_IES."""

SYSTEM_REVIEWER = f"""Sei un revisore esperto di annotazione morfosintattica dell'italiano. Ricevi una frase \
già annotata con il tagset EAGLES qui sotto e devi trovare SOLO i tag sbagliati.

{TAG_DEFINITIONS}

Regole:
- Controlla ogni token nel contesto della frase, con attenzione alle parole ambigue \
(che, come, dove, ci, ne, se, tutto, primo, stato, participi usati come aggettivi, nomi propri composti).
- Correggi solo quando sei sicuro che il tag è sbagliato. Se tutto è corretto, restituisci una lista vuota.
- Per ogni correzione indica il numero del token, il token stesso (copiato esattamente dalla frase), il nuovo tag e una motivazione breve."""


SYSTEM_TOOL_HINT = """

Hai a disposizione lo strumento lookup_lexicon(words): data una lista di parole, restituisce i tag con cui \
compaiono nel corpus di sviluppo e quante volte. Chiamalo solo per le parole di cui non sei sicuro \
(al massimo 10, in una sola chiamata): non passargli la frase intera. \
Il lessico è un aiuto, non una regola: conta il contesto della frase. \
Se per una parola il lessico mostra un solo tag, e questo è il tag già assegnato, NON cambiarlo. \
Se il tag assegnato non compare mai nel lessico per quella parola, controlla con attenzione. \
Quando hai finito di controllare, rispondi senza chiamare altri strumenti."""


def format_tokens(tokens: list[str]) -> str:
    return "\n".join(f"{i}. {t}" for i, t in enumerate(tokens, 1))


def format_tagged(tokens: list[str], tags: list[str]) -> str:
    return "\n".join(f"{i}. {t}\t{g}" for i, (t, g) in enumerate(zip(tokens, tags), 1))


def tagger_user(tokens: list[str]) -> str:
    return f"Annota questa frase ({len(tokens)} token):\n{format_tokens(tokens)}"


def reviewer_user(tokens: list[str], tags: list[str], hints: list[str] | None = None) -> str:
    msg = f"Frase annotata ({len(tokens)} token):\n{format_tagged(tokens, tags)}"
    if hints:
        msg += "\n\nAttenzione, nel corpus di sviluppo questi token compaiono di solito con altri tag:\n" + "\n".join(hints)
    return msg


# Indici di frasi del DevSet scelte perché brevi e ricche di tag diversi (vedi analisi dati).
FEWSHOT_DEV_IDX = [47, 250, 2367, 133]


def fewshot_messages(dev: list[Sentence], idxs: list[int] = FEWSHOT_DEV_IDX) -> list[tuple[str, str]]:
    """Coppie (user, assistant) da inserire prima della frase da annotare."""
    by_idx = {s.idx: s for s in dev}
    msgs = []
    for i in idxs:
        s = by_idx[i]
        # stessa forma JSON dell'output strutturato (schema TaggedSentence in agent.py)
        answer = json.dumps({"items": [{"token": t, "tag": g} for t, g in zip(s.tokens, s.gold)]}, ensure_ascii=False)
        msgs.append(("human", tagger_user(s.tokens)))
        msgs.append(("ai", answer))
    return msgs
