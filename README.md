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
| **3** | `step3
