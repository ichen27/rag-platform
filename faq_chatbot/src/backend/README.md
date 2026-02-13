# FAQ Chatbot Backend

## Overview

The backend uses a single combined RAG module `rag_system_combined.py` which contains:

- `SmartChunker`
- `SkillPulseRAGSystem` (base)
- `EnhancedRAGSystem` (custom prompt + optional 20‑turn memory)

Prefer running the enhanced server.

## Quick Start

### 1. Install Dependencies
```bash
uv pip install -r requirements.txt
```

### 2. Initialize the vector DB (first time)
```bash
python src/backend/initialize_txt_rag_database.py --force-rebuild
```

### 3. Start the enhanced server
```bash
python src/backend/app_enhanced.py
```
Server will start on `http://localhost:5001`

## API Endpoints

- `GET /api/health` – Health check (includes memory info when enhanced)
- `POST /api/chat` – Chat endpoint
- `POST /api/chat/clear-memory` – Clear conversation memory (enhanced only)

## Directory Structure
```
src/backend/
├── app_enhanced.py
├── rag_system_combined.py
├── initialize_txt_rag_database.py
├── inspect_db.py
├── test_chunking.py
├── test_memory.py
└── chroma_db/
```
