"""Esegue un esperimento e lo valuta.

Esempi:
  python run_experiment.py --provider gemini --model gemini-3.5-flash-lite --mode single --split DevSet --n 20
  python run_experiment.py --provider gemini --model gemini-3.5-flash-lite --mode full            # tutto il TestSet
  python run_experiment.py --provider ollama --model qwen3:8b --mode full --workers 1
  python run_experiment.py --compare results/A.jsonl results/B.jsonl

Le predizioni vengono salvate riga per riga in results/<nome>.jsonl: se il processo si interrompe,
rilanciando lo stesso comando riparte dalle frasi mancanti (non si ripaga ciò che è già fatto).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from data_utils import load_split, sample
from evaluate import compare, evaluate, mcnemar

RESULTS = Path(__file__).parent / "results"

# Errori di rete / server (non dipendono dal modello): la frase non va salvata, così al rilancio viene rifatta.
# Gli errori del modello (JSON non valido, rifiuti) NON sono qui: quelli fanno parte del risultato.
# Si guarda solo l'inizio del messaggio (il nome dell'eccezione): il testo dopo può contenere la risposta del modello.
NETWORK_ERROR = re.compile(r"^\w*(ConnectError|ConnectTimeout|ReadTimeout|WriteTimeout|PoolTimeout|Timeout|RemoteProtocolError|"
                           r"ConnectionError|ResourceExhausted|ServiceUnavailable)\w*\(|^(ClientError|ServerError|APIError|APIStatusError|HTTPStatusError|ResponseError)\(['\"]?(429|503)\b")


def load_preds(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        out[r["idx"]] = r
    return out


def summarize(sents, recs: dict[int, dict]) -> dict:
    r = evaluate(sents, {i: x["tags"] for i, x in recs.items()})
    done = [recs[s.idx] for s in sents if s.idx in recs]
    r["sentences"] = len(done)
    r["llm_calls"] = sum(x["llm_calls"] for x in done)
    r["tool_calls"] = sum(x.get("tool_calls", 0) for x in done)
    r["repaired"] = sum(x["status"] == "repaired" for x in done)
    r["seconds"] = round(sum(x["seconds"] for x in done), 1)
    return r


def print_summary(name: str, r: dict) -> None:
    unk = f"{r['unknown_accuracy']:.2f}" if r["unknown_accuracy"] is not None else "n/d"
    print(f"\n== {name}\n frasi {r['sentences']}  token {r['tokens']}  chiamate LLM {r['llm_calls']}  chiamate tool {r['tool_calls']}  riparate {r['repaired']}")
    print(f" accuracy {r['accuracy']:.2f}   parole sconosciute {unk}   macro-F1 {r['macro_f1']:.2f}")
    print(" confusioni più frequenti (gold → predetto):", ", ".join(f"{g}→{p} ×{n}" for (g, p), n in r["top_confusions"][:6]))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # su Windows la console (cp1252) non stampa le frecce "→"
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["gemini", "ollama"])
    ap.add_argument("--model", help="es. gemini-3.5-flash-lite oppure qwen3:8b")
    ap.add_argument("--mode", default="full", choices=["single", "validate", "full"])
    ap.add_argument("--tools", "--lexicon", dest="tools", action="store_true",
                    help="il revisore è un agente che può chiamare lookup_lexicon (solo con --mode full)")
    ap.add_argument("--split", default="TestSet", choices=["TestSet", "DevSet"])
    ap.add_argument("--n", type=int, default=0, help="numero di frasi (0 = tutte)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4, help="frasi in parallelo (1 per Ollama)")
    ap.add_argument("--rps", type=float, default=None, help="limite richieste al secondo")
    ap.add_argument("--name", default=None)
    ap.add_argument("--compare", nargs=2, metavar=("BASE", "AGENT"))
    a = ap.parse_args()

    if a.compare:
        test = load_split(a.split)
        base, agent = load_preds(Path(a.compare[0])), load_preds(Path(a.compare[1]))
        common = [s for s in test if s.idx in base and s.idx in agent]
        for name, recs in ((a.compare[0], base), (a.compare[1], agent)):
            print_summary(name, summarize(common, recs))
        bt = {i: r["tags"] for i, r in base.items()}
        at = {i: r["tags"] for i, r in agent.items()}
        print("\n", compare(common, bt, at), f" p-value McNemar = {mcnemar(common, bt, at):.4f}")
        return

    if not (a.provider and a.model):
        ap.error("servono --provider e --model (oppure --compare)")

    from agent import build_agent, tag_sentence
    from llm import USAGE, get_llm

    dev = load_split("DevSet")
    sents = load_split(a.split)
    if a.split == "DevSet":  # non valutare sulle frasi usate come esempi few-shot
        from prompts import FEWSHOT_DEV_IDX
        sents = [s for s in sents if s.idx not in FEWSHOT_DEV_IDX]
    if a.n:
        sents = sorted(sample(sents, a.n, seed=a.seed), key=lambda s: s.idx)

    name = a.name or f"{a.split}_{a.provider}_{a.model.replace(':', '-').replace('/', '-')}_{a.mode}{'_tools' if a.tools else ''}"
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / f"{name}.jsonl"
    done = load_preds(out_path)
    todo = [s for s in sents if s.idx not in done]
    print(f"{name}: {len(sents)} frasi, già fatte {len(sents) - len(todo)}, da fare {len(todo)}")

    app = build_agent(get_llm(a.provider, a.model, a.rps), dev, mode=a.mode, tools=a.tools)

    def run(s):
        t0 = time.time()
        st = tag_sentence(app, s.tokens)
        for entry in st.get("log", []):
            if NETWORK_ERROR.search(str(entry.get("error", ""))):
                raise RuntimeError(f"errore di rete/server alla frase {s.idx} ({entry['node']}): {entry['error'][:120]}")
        return {"idx": s.idx, "tags": st["tags"], "first_pass_tags": st.get("first_pass_tags"),
                "status": st.get("status", "ok"), "attempts": st.get("attempts"), "reviews": st.get("reviews", 0),
                "llm_calls": st.get("llm_calls", 0), "tool_calls": st.get("tool_calls", 0), "seconds": round(time.time() - t0, 2), "log": st.get("log", [])}

    with out_path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        futures = [ex.submit(run, s) for s in todo]
        for fut in tqdm(as_completed(futures), total=len(futures)):
            try:
                rec = fut.result()
            except Exception as e:  # una frase fallita non blocca l'esperimento: rilanciando verrà ritentata
                tqdm.write(f"errore: {e!r}"[:300])
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            done[rec["idx"]] = rec

    r = summarize(sents, done)
    print_summary(name, r)
    usage = USAGE.summary(a.model)  # solo le chiamate di questa esecuzione (non quelle di eventuali riprese precedenti)
    print(" uso del modello:", usage)
    (RESULTS / f"{name}.summary.json").write_text(
        json.dumps({k: v for k, v in r.items() if k != "top_confusions"} | {"top_confusions": [[g, p, n] for (g, p), n in r["top_confusions"]], "usage": usage, "args": vars(a)},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    if a.mode == "full":  # quanto ha aiutato il revisore rispetto al primo passaggio, sulle stesse frasi
        first = {i: x["first_pass_tags"] or x["tags"] for i, x in done.items() if i in {s.idx for s in sents}}
        final = {i: x["tags"] for i, x in done.items() if i in first}
        print(" effetto del revisore:", compare(sents, first, final), f" p-value = {mcnemar(sents, first, final):.4f}")


if __name__ == "__main__":
    main()
