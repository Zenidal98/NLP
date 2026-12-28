# Agente LangGraph per il PoS tagging dell'italiano (EVALITA 2007)

Progetto n. 1 del corso di NLP (prof. Tamburini): un agente LLM costruito con LangGraph,
confrontato con un LLM a singolo passaggio e con un modello locale.

**Domanda di ricerca:** un workflow agentico (tagger → validatore → revisore, con cicli) migliora
il PoS tagging rispetto a un singolo passaggio dello stesso LLM? E cambia qualcosa tra un modello in cloud e uno locale?

## Esperimenti

| | single | validate | full | full + tools |
|---|---|---|---|---|
| Gemini (API) | ✓ | ✓ | ✓ | ✓ |
| Modello locale (Ollama, qwen3:8b) | ✓ | ✓ | ✓ | ✓ |

- **single**: un solo passaggio LLM (se l'output è malformato, riallineamento deterministico)
- **validate**: + retry guidato dagli errori del validatore
- **full**: + revisore LLM con ciclo (max 2 revisioni)
- **tools** (`--tools`): il revisore è un vero agente con il tool `lookup_lexicon(words)` (tag visti nel DevSet, mai il TestSet); decide lui se e per quali parole chiamarlo (nodi investigate → tools → decide)

Riferimenti: baseline "tag più frequente" = 90,41% (parole sconosciute 37,11%); risultati ufficiali EVALITA 2007 (da citare dal paper).

## Setup

```bash
uv venv --python 3.12
.venv\Scripts\activate            # Windows
uv pip install -r requirements.txt
```
Crea il file `.env` (non va su Git) con la chiave di Google AI Studio:
```
GOOGLE_API_KEY=la-tua-chiave
```
Metti i file del docente in `data/` (DevSet_EAGLES.txt, DevSet_DISTRIB.txt, TestSet_EAGLES.txt,
TestSet_DISTRIB.txt, UnknownWordsEVALITA07). **Non pubblicare `data/`**: la licenza lo vieta.

Modello locale: installa Ollama, poi `ollama pull qwen3:8b`.

## Comandi

```bash
python data_utils.py                                  # controlla i dati
python evaluate.py                                    # baseline statistica + self-test

# prima piccoli campioni sul DevSet, poi tutto il TestSet (--n 0, --split TestSet)
python run_experiment.py --provider gemini --model gemini-3.5-flash-lite --mode single --split DevSet --n 20
python run_experiment.py --provider gemini --model gemini-3.5-flash-lite --mode full --tools --split DevSet --n 20
python run_experiment.py --provider ollama --model qwen3:8b --mode full --workers 1 --split DevSet --n 20

python run_experiment.py --compare results/<single>.jsonl results/<full>.jsonl
langgraph dev                                         # LangGraph Studio (richiede PROVIDER, MODEL e MODE nel .env)
```
Le predizioni sono salvate in `results/*.jsonl`, con il log di ogni nodo (correzioni del revisore incluse,
utile per l'analisi degli errori). Se si interrompe, rilancia lo stesso comando: riprende da dove era.
Per sviluppare i prompt usa `--split DevSet`, e lascia il TestSet alle esecuzioni finali.

## File

- `data_utils.py`: caricamento, divisione in frasi (P_EOS), decodifica entità HTML
- `prompts.py`: definizioni del tagset EAGLES, prompt di tagger e revisore, few-shot dal DevSet
- `llm.py`: crea il modello (Gemini o Ollama) con la stessa interfaccia
- `agent.py`: il grafo LangGraph (stato, nodi, archi condizionali, cicli)
- `evaluate.py`: accuracy (come Scorer.c), parole sconosciute, F1 per tag, McNemar
- `run_experiment.py`: esecuzione parallela con ripresa, riepilogo, confronti
- `langgraph.json`: configurazione per LangGraph Studio
