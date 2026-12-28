That renderer is still choking on the Mermaid `flowchart` syntax (specifically `<br/>` / quoted node labels inside `subgraph` or `{...}` diamonds). The cleanest fix that works everywhere—GitHub, VS Code, Notion, and strict Markdown viewers—is replacing the Mermaid block with a plain `text` architecture diagram (or a clean `<details>` toggle if you want it collapsible).

Here is the updated `README.md` with the Mermaid block removed and the diagram rendered as a safe `text` block:

```markdown
# Tamil Nadu Agriculture Schemes — Hybrid RAG Chatbot

A production-ready Hybrid Retrieval-Augmented Generation (RAG) chatbot for Tamil Nadu agriculture and paddy schemes. It combines **FAISS** vector search, a **NetworkX** knowledge graph (180 nodes / 223 edges), a **Tavily** REST API web-search fallback, a **Streamlit** UI, and **Docker** support.

---

## Architecture Diagram

```text
+-------------------------------------------------------------------+
|                  OFFLINE DATA PIPELINE (STEPS 1-5)                |
+-------------------------------------------------------------------+
|  Step 1: TNAU Agritech Scraper                                    |
|         |                                                         |
|         v                                                         |
|  Step 2: Clean & Chunk Documents                                  |
|         |------------------------+                                |
|         v                        v                                |
|  Step 3: FAISS Index      Step 4: KG Extraction                   |
|                              |                                    |
|                              v                                    |
|                           Step 5: NetworkX JSON                   |
|                           (180 nodes / 223 edges)                 |
+-------------------------------------------------------------------+
          |                               |
          | (data/artifacts/faiss_index)  | (data/artifacts/schemes_networkx.json)
          v                               v
+-------------------------------------------------------------------+
|                 RUNTIME HYBRID RAG & UI (STEPS 6-7)               |
+-------------------------------------------------------------------+
|  User Query --> Step 7: Streamlit UI (step7_app.py)               |
|                        |                                          |
|                        v                                          |
|                 Step 6: Hybrid Retriever (step6_hybrid_retriever) |
|                   |-- FAISS Vector Store (Top-K L2 distance)      |
|                   |-- NetworkX Graph (keyword + 1-hop neighbors)  |
|                   |                                               |
|                   +-- Fallback Gate: best_dist > 0.80 AND kg == 0 |
|                         |-- No  --> format_context_for_prompt()   |
|                         +-- Yes --> Tavily REST API               |
|                                     ([api.tavily.com/search](https://api.tavily.com/search))       |
|                                           |                       |
|                                           v                       |
|                                     format_context_for_prompt()   |
|                                     (UNTRUSTED_* delimiters)      |
|                                           |                       |
|                                           v                       |
|                                     ChatOpenAI                    |
|                                     (Grounded answer + cites)     |
+-------------------------------------------------------------------+
```

---

## Project Structure

```text
tn_agri_rag/
├── .dockerignore                 # Excludes .venv, .env, .git, __pycache__
├── .env                          # Local secrets (OPENAI_API_KEY, TAVILY_API_KEY)
├── .gitignore                    # Keeps secrets & generated artifacts out of Git
├── config.py                     # Centralized .env loading, paths, URL policies
├── Dockerfile                    # python:3.12-slim container with healthcheck
├── docker-compose.yml            # Container orchestration & ./data volume mount
├── requirements.txt              # Python dependencies
├── step1_scrape_...py            # Step 1: Scrape TNAU Agritech portal
├── step2_clean_chunk_...py       # Step 2: Clean & chunk documents
├── step3_embed_vectordb.py       # Step 3: Build & load FAISS vector store
├── step4_extract_kg_...py        # Step 4: Extract scheme/subsidy entities & relations
├── step5_build_query_networkx.py # Step 5: Build, save & query NetworkX JSON
├── step6_hybrid_retriever.py     # Step 6: Hybrid RAG + Tavily fallback + prompt framing
├── step7_app.py                  # Step 7: Streamlit chatbot UI
└── data/                         # Mounted volume: chunks, FAISS index, NetworkX JSON
```

---

## Pipeline Overview (Steps 1–7)

| Step | Script | Role |
|---|---|---|
| **1** | `step1_scrape_...py` | Scrapes Tamil Nadu agriculture scheme pages from the TNAU Agritech portal. |
| **2** | `step2_clean_chunk_...py` | Cleans raw text and splits it into chunks with `chunk_id` and `source_url` metadata. |
| **3** | `step3_embed_vectordb.py` | Embeds chunks and persists/loads the local **FAISS** index. |
| **4** | `step4_extract_kg_...py` | Extracts scheme/subsidy entities and relationships for the knowledge graph. |
| **5** | `step5_build_query_networkx.py` | Saves/loads the **NetworkX** graph JSON (180 nodes / 223 edges) and handles keyword queries. |
| **6** | `step6_hybrid_retriever.py` | Runs FAISS + NetworkX, evaluates the `0.80` L2 distance fallback gate, queries Tavily when needed, and formats `<<<BEGIN_UNTRUSTED_*>>>` context blocks. |
| **7** | `step7_app.py` | Serves the **Streamlit** chat interface with sidebar toggles, L2 cutoff slider, inline citations, and expandable source drawers. |

---

## Quick Start (Local Python)

### 1. Create & Activate Virtual Environment

```powershell
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure `.env`

Create a `.env` file in the project root (`tn_agri_rag/.env`):

```dotenv
OPENAI_API_KEY=sk-...
CHAT_MODEL=gpt-4o-mini

ENABLE_WEB_FALLBACK=true
WEB_FALLBACK_MAX_DISTANCE=0.80
WEB_SEARCH_PROVIDER=tavily
TAVILY_API_KEY=tvly-...
WEB_SEARCH_TIMEOUT=15
WEB_SEARCH_MAX_RESULTS=4
```

`config.py` loads `.env` relative to `Path(__file__).resolve().parent`, so both CLI scripts and Streamlit read the keys consistently regardless of working directory.

### 4. Build Index & Graph (Steps 1–5)

Run your Step 1–5 scripts in sequence to populate `data/` with the processed chunks, FAISS index, and NetworkX JSON file.

### 5. Verify Step 6 (Hybrid Retriever + Web Fallback)

```bash
python step6_hybrid_retriever.py
```

Expected output behavior:
- **In-scope query** (`What subsidy applies to Seed Multiplication Scheme for paddy?`): `best_dist` below `0.80` (e.g., `0.629`), KG hits present (`kg=22`), `web_fallback=False`.
- **Out-of-scope query** (`PM-KISAN latest installment eligibility Tamil Nadu 2026`): `best_dist` above `0.80` (e.g., `0.978`), `kg=0`, `web_fallback=True`, and `web_hits > 0` from Tavily.

### 6. Launch Step 7 (Streamlit UI)

```bash
streamlit run step7_app.py
```

Open `http://localhost:8501`. Use the sidebar to toggle **Vector Search (FAISS)**, **Knowledge Graph (NetworkX)**, and **Web Search Fallback**, and tune **Top-K Vector Chunks**, **Max Graph Triples**, and the **Web Fallback L2 Cutoff**.

---

## Run with Docker

### 1. Start the Container

Make sure `.env` and `data/` exist at the project root, then run:

```bash
docker compose up -d --build
```

The app will be available at `http://localhost:8501` with a built-in `/_stcore/health` check and `./data:/app/data` volume mount.

### 2. Smoke-Test Step 6 Inside the Container

```bash
docker compose exec tn-agri-rag python step6_hybrid_retriever.py
```

### 3. View Logs / Stop

```bash
docker compose logs -f tn-agri-rag
docker compose down
```

---

## Key Design Decisions

- **Tavily REST API over HTML Scraping / `ddgs`:** Plain `requests.post` against `https://api.tavily.com/search` avoids Windows Application Control DLL blocks (`primp`) and DuckDuckGo HTML bot-challenge pages.
- **Pre-LLM Fallback Gate:** `retrieve_hybrid_context()` evaluates the `0.80` L2 distance cutoff and KG hit count *before* calling the LLM, keeping web results grounded in the same prompt turn.
- **Prompt-Injection Framing:** `format_context_for_prompt()` wraps retrieved vector chunks, graph triples, and web snippets inside `<<<BEGIN_UNTRUSTED_*>>>` delimiters so `ChatOpenAI` treats them strictly as reference data.
- **Separate URL Filtering:** Strict `agritech.tnau.ac.in` allowlisting stays on ingestion/scraping, while web fallback allows safe external `http(s)` (or `.gov.in`) URLs so national schemes like PM-KISAN aren't dropped.
- **Cross-Platform Paths:** Keep `FAISS_DIR` and `GRAPH_NX_JSON` anchored to `Path(__file__).resolve().parent / "data"` so the same codebase works on both Windows and Linux Docker containers.

---

## Troubleshooting

- **`KeyError: 'TAVILY_API_KEY'` in one-liners:** Shell commands don't auto-load `.env`. Test Tavily connectivity with `dotenv`:
  ```powershell
  python -c "import os, requests; from dotenv import load_dotenv; load_dotenv('.env'); k = os.getenv('TAVILY_API_KEY', ''); print('key_loaded=', bool(k)); r = requests.post('[https://api.tavily.com/search](https://api.tavily.com/search)', headers={'Authorization': f'Bearer {k}'}, json={'query': 'PM-KISAN eligibility Tamil Nadu', 'search_depth': 'basic', 'max_results': 3}, timeout=15); print(r.status_code, len(r.json().get('results', [])))"
  ```
- **`web_fallback=True` but `web_hits=0`:** Check that `WEB_SEARCH_PROVIDER=tavily` and `TAVILY_API_KEY` are set in `.env`, inspect any `Tavily HTTP 4xx` warnings in the console, and confirm external `.gov.in` URLs aren't blocked by `config.is_safe_url`.

```
