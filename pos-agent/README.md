# Agente LangGraph per il PoS tagging dell'italiano (EVALITA 2007)

Progetto n. 1 del corso di NLP (prof. Tamburini): un agente LLM costruito con LangGraph,
confrontato con un LLM a singolo passaggio e con un modello locale.

**Domanda di ricerca:** un workflow agentico (tagger → validatore → revisore, con cicli) migliora
il PoS tagging rispetto a un singolo passaggio dello stesso LLM? E cambia qualcosa tra un modello in cloud e uno locale?

## Esperimenti (design 2 × 3)

| | single | validate | full | full + tools |
|---|---|---|---|---|
| Gemini Flash (API) | ✓ | ✓ | ✓ | opzionale |
| Modello locale (Ollama, es. qwen3:8b) | ✓ | ✓ | ✓ | opzionale |

- **single**: un solo passaggio LLM (se l'output è malformato, riallineamento deterministico)
- **validate**: + retry guidato dagli errori del validatore
- **full**: + revisore LLM con ciclo (max 2 revisioni)
- **tools** (`--tools`): il revisore è un vero agente con il tool `lookup_lexicon(words)` (tag visti nel DevSet, mai il TestSet); decide lui se e per quali parole chiamarlo (nodi investigate → tools → decide)

Riferimenti: baseline "tag più frequente" = 90,41% (parole sconosciute 37,11%); risultati ufficiali EVALITA 2007 (da citare dal paper).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env            # poi incolla la chiave API e il nome del modello
```
Metti i file del docente in `data/` (DevSet_EAGLES.txt, DevSet_DISTRIB.txt, TestSet_EAGLES.txt,
TestSet_DISTRIB.txt, UnknownWordsEVALITA07). **Non pubblicare `data/`**: la licenza lo vieta.

Modello locale: installa Ollama, poi `ollama pull qwen3:8b` (alternativa più leggera: un Gemma da ~4 GB).

## Comandi

```bash
python data_utils.py                                  # controlla i dati
python evaluate.py                                    # baseline statistica + self-test
python run_experiment.py --provider fake --n 20       # prova il grafo senza spendere nulla

# prima piccoli campioni, poi tutto il TestSet (--n 0)
python run_experiment.py --provider gemini --model <modello> --mode single --n 20
python run_experiment.py --provider gemini --model <modello> --mode full   --n 20
python run_experiment.py --provider ollama --model qwen3:8b  --mode full   --n 20 --workers 1

python run_experiment.py --compare results/<single>.jsonl results/<full>.jsonl
langgraph dev                                         # LangGraph Studio: grafo visuale e debug passo passo
```
Le predizioni sono salvate in `results/*.jsonl`, con il log di ogni nodo (correzioni del revisore incluse,
utile per l'analisi degli errori). Se si interrompe, rilancia lo stesso comando: riprende da dove era.
Per sviluppare i prompt usa `--split DevSet`, e lascia il TestSet alle esecuzioni finali.

## File

- `data_utils.py`: caricamento, divisione in frasi (P_EOS), decodifica entità HTML
- `prompts.py`: definizioni del tagset EAGLES, prompt di tagger e revisore, few-shot dal DevSet
- `llm.py`: Gemini / Ollama / finto con la stessa interfaccia
- `agent.py`: il grafo LangGraph (stato, nodi, archi condizionali, cicli)
- `evaluate.py`: accuracy (come Scorer.c), parole sconosciute, F1 per tag, McNemar
- `run_experiment.py`: esecuzione parallela con ripresa, riepilogo, confronti
- `fake_llm.py`: LLM simulato per testare il grafo senza costi

## Piano fino all'11 dicembre

- 28-30 nov: setup, prova su 20 frasi del DevSet, sistemazione dei prompt
- 1-3 dic: Gemini single/validate/full su 100 frasi del DevSet, poi sul TestSet completo
- 4-6 dic: modello locale (stesse configurazioni), configurazione tools
- 7-8 dic: analisi errori (confusioni, correzioni giuste e sbagliate del revisore, parole sconosciute)
- 9-11 dic: relazione, figure (grafo da `draw_mermaid` o Studio), pulizia del codice
