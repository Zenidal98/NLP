"""Analisi dei risultati salvati in results/ (TestSet). Non chiama nessun modello e non modifica nulla.

Uso:  python analisi.py              (stampa tutte le sezioni; con --sezione 3 solo la terza)

Sezioni:
  1  tabella 2x4 (Gemini/Qwen x single/validate/full/full_tools) + baseline "tag più frequente nel DevSet"
  2  effetto del revisore in full_tools, con e senza chiamate al tool
  3  concentrazione dell'effetto: le 10 frasi che pesano di più + intervalli di confidenza (bootstrap per frase)
  4  token rovinati dal revisore: il tag originale era il più frequente nel DevSet?
     parole cercate col tool: il nuovo tag è quello suggerito dal lessico?
  5  le 10 confusioni principali per modello
  6  esempi di correzioni giuste e sbagliate del revisore
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from agent import build_lexicon  # lo stesso lessico usato dal tool lookup_lexicon
from data_utils import Sentence, load_split
from evaluate import compare, evaluate, mcnemar

RESULTS = Path(__file__).parent / "results"
MODELLI = {"Gemini": "test_gem", "Qwen": "test_qwen"}  # prefisso dei file in results/
MODI = ["single", "validate", "full", "full_tools"]
BOOTSTRAP = 2000  # ricampionamenti per gli intervalli di confidenza


# ----------------------------------------------------------------------------- dati

def carica():
    """Restituisce (test, dev, risultati) con risultati[modello][modo] = {idx frase: record del .jsonl}."""
    test, dev = load_split("TestSet"), load_split("DevSet")
    ris = {}
    for modello, prefisso in MODELLI.items():
        ris[modello] = {}
        for modo in MODI:
            righe = (json.loads(r) for r in (RESULTS / f"{prefisso}_{modo}.jsonl").read_text(encoding="utf-8").splitlines())
            ris[modello][modo] = {r["idx"]: r for r in righe}
            assert len(ris[modello][modo]) == len(test), f"{modello} {modo}: servono {len(test)} frasi"
    return test, dev, ris


def tag_di(recs: dict, campo: str = "tags") -> dict[int, list[str]]:
    """Tag finali (o del primo passaggio) di ogni frase. Il primo passaggio può mancare: in quel caso vale il finale."""
    return {i: (r.get(campo) or r["tags"]) for i, r in recs.items()}


def piu_frequenti(dev: list[Sentence]) -> dict[str, str]:
    """Per ogni parola del DevSet, il tag con cui compare più spesso."""
    freq: dict[str, Counter] = defaultdict(Counter)
    for s in dev:
        for tok, g in zip(s.tokens, s.gold):
            freq[tok][g] += 1
    return {tok: c.most_common(1)[0][0] for tok, c in freq.items()}


def corretti(s: Sentence, tags: list[str]) -> int:
    return sum(g == t for g, t in zip(s.gold, tags))


def titolo(testo: str) -> None:
    print(f"\n{'=' * 100}\n{testo}\n{'=' * 100}")


# ----------------------------------------------------------------------------- 1. tabella 2x4

def sezione_tabella(test, dev, ris):
    titolo("1. Tabella 2x4 + baseline (TestSet, 670 frasi, 17.313 token)")
    mft = piu_frequenti(dev)
    base = evaluate(test, {s.idx: [mft.get(t, "NN") for t in s.tokens] for s in test})
    print(f"{'sistema':22s} {'acc':>6s} {'sconosciute':>12s} {'macro-F1':>9s} {'riparate':>9s} {'chiamate LLM':>13s} {'chiamate tool':>14s}")
    print(f"{'baseline (tag più freq.)':22s} {base['accuracy']:6.2f} {base['unknown_accuracy']:12.2f} {base['macro_f1']:9.2f} {'-':>9s} {'-':>13s} {'-':>14s}")
    for modello in MODELLI:
        for modo in MODI:
            recs = ris[modello][modo]
            r = evaluate(test, tag_di(recs))
            riparate = sum(x["status"] == "repaired" for x in recs.values())
            print(f"{modello + ' ' + modo:22s} {r['accuracy']:6.2f} {r['unknown_accuracy']:12.2f} {r['macro_f1']:9.2f} {riparate:9d} "
                  f"{sum(x['llm_calls'] for x in recs.values()):13d} {sum(x['tool_calls'] for x in recs.values()):14d}")


# ----------------------------------------------------------------------------- 2. revisore con/senza tool

def sezione_revisore(test, dev, ris):
    titolo("2. Effetto del revisore in full_tools (primo passaggio -> finale), con e senza chiamate al tool")
    print(f"{'modello / gruppo':30s} {'frasi':>6s} {'token':>6s} {'acc prima':>10s} {'acc dopo':>9s} {'corretti':>9s} {'rovinati':>9s} {'netto':>6s} {'p':>8s}")
    for modello in MODELLI:
        recs = ris[modello]["full_tools"]
        prima, dopo = tag_di(recs, "first_pass_tags"), tag_di(recs)
        gruppi = {"con tool": [s for s in test if recs[s.idx]["tool_calls"] > 0],
                  "senza tool": [s for s in test if recs[s.idx]["tool_calls"] == 0],
                  "tutte": test}
        for nome, sents in gruppi.items():
            n = sum(len(s.gold) for s in sents)
            c = compare(sents, prima, dopo)
            ap = 100 * sum(corretti(s, prima[s.idx]) for s in sents) / n
            ad = 100 * sum(corretti(s, dopo[s.idx]) for s in sents) / n
            print(f"{modello + ' ' + nome:30s} {len(sents):6d} {n:6d} {ap:10.2f} {ad:9.2f} {c['fixed_by_agent']:9d} "
                  f"{c['broken_by_agent']:9d} {c['net_gain']:+6d} {mcnemar(sents, prima, dopo):8.4f}")


# ----------------------------------------------------------------------------- 3. concentrazione e bootstrap

def sezione_concentrazione(test, dev, ris):
    titolo("3a. Le 10 frasi che pesano di più sull'effetto del revisore in full_tools (token corretti dopo - prima)")
    for modello in MODELLI:
        recs = ris[modello]["full_tools"]
        prima, dopo = tag_di(recs, "first_pass_tags"), tag_di(recs)
        delta = {s.idx: corretti(s, dopo[s.idx]) - corretti(s, prima[s.idx]) for s in test}
        ordine = sorted(delta, key=lambda i: -abs(delta[i]))
        tot_abs, netto = sum(abs(d) for d in delta.values()), sum(delta.values())
        top = ordine[:10]
        print(f"\n{modello}: effetto netto {netto:+d} token; frasi toccate dal revisore {sum(d != 0 for d in delta.values())}; "
              f"le 10 frasi principali spiegano {sum(abs(delta[i]) for i in top)} su {tot_abs} token di variazione assoluta "
              f"({100 * sum(abs(delta[i]) for i in top) / tot_abs:.0f}%) e {sum(delta[i] for i in top):+d} del netto")
        by = {s.idx: s for s in test}
        for i in top:
            print(f"  idx {i:3d}  {delta[i]:+4d}  ({len(by[i].gold):3d} token, tool {recs[i]['tool_calls']}, revisioni {recs[i]['reviews']}, {recs[i]['status']})")

    titolo(f"3b. Differenze di accuratezza tra modi, con intervallo di confidenza al 95% (bootstrap per frase, {BOOTSTRAP} ricampionamenti)")
    print("Si ricampionano le FRASI (non i token) con reinserimento, perché i token di una frase non sono indipendenti.")
    print(f"{'confronto':28s} {'differenza (punti)':>19s} {'IC 95%':>20s}  {'netto token':>12s}  {'zero escluso?':>14s}")
    rng = random.Random(0)
    n_frasi = len(test)
    lunghezze = [len(s.gold) for s in test]
    campioni = [rng.choices(range(n_frasi), k=n_frasi) for _ in range(BOOTSTRAP)]  # stessi ricampionamenti per tutti i confronti
    confronti = [("validate", "single"), ("full", "single"), ("full_tools", "single"), ("full_tools", "full")]
    for modello in MODELLI:
        for modo, rif in confronti:
            t, base = tag_di(ris[modello][modo]), tag_di(ris[modello][rif])
            d = [corretti(s, t[s.idx]) - corretti(s, base[s.idx]) for s in test]
            stime = sorted(100 * sum(d[i] for i in c) / sum(lunghezze[i] for i in c) for c in campioni)
            lo, hi = stime[int(0.025 * BOOTSTRAP)], stime[int(0.975 * BOOTSTRAP) - 1]
            punto = 100 * sum(d) / sum(lunghezze)
            print(f"{modello + ' ' + modo + ' - ' + rif:28s} {punto:+19.2f} {f'[{lo:+.2f}, {hi:+.2f}]':>20s}  {sum(d):+12d}  {'sì' if lo > 0 or hi < 0 else 'NO':>14s}")


# ----------------------------------------------------------------------------- 4. token rovinati e tag più frequente

def sezione_frequenti(test, dev, ris):
    titolo("4. Token rovinati dal revisore: il tag originale era quello più frequente per quella parola nel DevSet?")
    mft = piu_frequenti(dev)
    print(f"{'modello / modo':24s} {'rovinati':>9s} {'orig = più freq.':>17s} {'orig diverso':>13s} {'parola mai vista':>17s} | "
          f"{'tag giusti (base)':>18s} {'di cui = più freq.':>19s}")
    for modello in MODELLI:
        for modo in ("full", "full_tools"):
            recs = ris[modello][modo]
            prima, dopo = tag_di(recs, "first_pass_tags"), tag_di(recs)
            rov = Counter()
            giusti = Counter()
            for s in test:
                for tok, g, p, q in zip(s.tokens, s.gold, prima[s.idx], dopo[s.idx]):
                    if p == g:  # il primo passaggio aveva ragione
                        giusti["tot"] += 1
                        giusti["freq"] += mft.get(tok) == p
                        if q != g:
                            rov["tot"] += 1
                            rov["mai visto" if tok not in mft else "freq" if mft[tok] == p else "altro"] += 1
            print(f"{modello + ' ' + modo:24s} {rov['tot']:9d} {rov['freq']:9d} ({100 * rov['freq'] / max(1, rov['tot']):3.0f}%) {rov['altro']:6d} ({100 * rov['altro'] / max(1, rov['tot']):3.0f}%) "
                  f"{rov['mai visto']:8d} ({100 * rov['mai visto'] / max(1, rov['tot']):3.0f}%) | {giusti['tot']:18d} {giusti['freq']:11d} ({100 * giusti['freq'] / giusti['tot']:3.0f}%)")
    print("\nLettura: se tra i token rovinati la quota 'orig = più freq.' è simile a quella di tutti i tag giusti (colonna a destra),")
    print("il revisore non sta rovinando in modo particolare i casi 'facili'; se è più bassa, tende a toccare i casi già insoliti.")


def cambi_con_ricerca(rec: dict) -> dict[int, bool]:
    """Posizione del token -> la parola era già stata cercata col tool quando il revisore l'ha cambiata (ultima modifica)?"""
    cercate, cambi = set(), {}
    for passo in rec["log"]:
        for chiamata in passo.get("tool_calls", []):
            parole = chiamata["args"].get("words", [])
            if isinstance(parole, list):
                cercate |= {str(w).lower() for w in parole[:10]}  # il tool risponde solo sulle prime 10
        for c in passo.get("applied", []):
            cambi[c["i"] - 1] = c["token"].lower() in cercate
    return cambi


def sezione_lessico(test, dev, ris):
    titolo("4b. Token cambiati dal revisore in full_tools, solo parole cercate col tool: dove sta il nuovo tag nel lessico?")
    lessico = build_lexicon(dev)
    colonne = ["più frequente", "altro presente", "mai con la parola", "parola non nel lessico"]
    for modello in MODELLI:
        recs = ris[modello]["full_tools"]
        prima, dopo = tag_di(recs, "first_pass_tags"), tag_di(recs)
        conta = {esito: Counter() for esito in ("corretti", "rovinati", "errore -> altro errore")}
        non_cercate = Counter()
        for s in test:
            cercata = cambi_con_ricerca(recs[s.idx])
            for j, (tok, g, p, q) in enumerate(zip(s.tokens, s.gold, prima[s.idx], dopo[s.idx])):
                if p == q:
                    continue
                esito = "corretti" if q == g else "rovinati" if p == g else "errore -> altro errore"
                if not cercata[j]:
                    non_cercate[esito] += 1
                    continue
                voci = lessico.get(tok.lower())
                if not voci:
                    dove = "parola non nel lessico"
                elif q not in voci:
                    dove = "mai con la parola"
                else:  # a pari merito vale come più frequente
                    dove = "più frequente" if voci[q] == max(voci.values()) else "altro presente"
                conta[esito][dove] += 1
        print(f"\n{modello:24s} {'cercati':>8s} " + " ".join(f"{c:>23s}" for c in colonne) + f" {'(non cercati)':>14s}")
        for esito, c in conta.items():
            n = sum(c.values())
            print(f"  {esito:22s} {n:8d} " + " ".join(f"{f'{c[k]} ({100 * c[k] / max(1, n):.0f}%)':>23s}" for k in colonne) + f" {non_cercate[esito]:14d}")


# ----------------------------------------------------------------------------- 5. confusioni

def sezione_confusioni(test, dev, ris):
    titolo("5. Le 10 confusioni principali per modello (gold -> predetto), nei modi single e full_tools")
    for modello in MODELLI:
        conf = {}
        for modo in ("single", "full_tools"):
            t = tag_di(ris[modello][modo])
            conf[modo] = Counter((g, p) for s in test for g, p in zip(s.gold, t[s.idx]) if g != p)
        print(f"\n{modello}  (errori totali: single {sum(conf['single'].values())}, full_tools {sum(conf['full_tools'].values())})")
        print(f"  {'gold -> predetto':26s} {'single':>7s} {'full_tools':>11s}")
        for (g, p), n in conf["single"].most_common(10):
            print(f"  {g + ' -> ' + p:26s} {n:7d} {conf['full_tools'][(g, p)]:11d}")


# ----------------------------------------------------------------------------- 6. esempi

def sezione_esempi(test, dev, ris):
    titolo("6. Esempi di correzioni del revisore in full_tools: 5 giuste e 5 sbagliate per modello")
    print("Per ogni tipo (originale -> revisione) più frequente si mostra la prima occorrenza, in ordine di idx.")
    mft = piu_frequenti(dev)
    for modello in MODELLI:
        recs = ris[modello]["full_tools"]
        prima, dopo = tag_di(recs, "first_pass_tags"), tag_di(recs)
        esempi = {"giuste": defaultdict(list), "sbagliate": defaultdict(list)}
        for s in test:
            for j, (tok, g, p, q) in enumerate(zip(s.tokens, s.gold, prima[s.idx], dopo[s.idx])):
                if p != q and (p == g or q == g):
                    esempi["sbagliate" if p == g else "giuste"][(p, q)].append((s, j))
        for tipo in ("giuste", "sbagliate"):
            totale = sum(len(v) for v in esempi[tipo].values())
            print(f"\n{modello} - correzioni {tipo} ({totale} in tutto)")
            piu_comuni = sorted(esempi[tipo].items(), key=lambda kv: -len(kv[1]))[:5]
            for (p, q), lista in piu_comuni:
                s, j = lista[0]
                tok = s.tokens[j]
                contesto = " ".join(s.tokens[max(0, j - 5):j]) + f" [[{tok}]] " + " ".join(s.tokens[j + 1:j + 4])
                note = []
                if tok not in mft:
                    note.append("parola mai vista nel DevSet")
                else:
                    note.append(f"nel DevSet è di solito {mft[tok]}")
                note.append(f"il revisore ha usato il lessico in questa frase" if recs[s.idx]["tool_calls"] else "senza chiamate al tool")
                print(f"  {p} -> {q}  x{len(lista)}  (idx {s.idx}, gold {s.gold[j]})  «{contesto}»  | {'; '.join(note)}")


# ----------------------------------------------------------------------------- main

SEZIONI = {1: sezione_tabella, 2: sezione_revisore, 3: sezione_concentrazione, 4: lambda *a: (sezione_frequenti(*a), sezione_lessico(*a)), 5: sezione_confusioni, 6: sezione_esempi}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # su Windows la console (cp1252) non stampa le frecce
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sezione", type=int, choices=SEZIONI, help="stampa solo questa sezione")
    a = ap.parse_args()
    test, dev, ris = carica()
    for n, fun in SEZIONI.items():
        if a.sezione in (None, n):
            fun(test, dev, ris)


if __name__ == "__main__":
    main()
