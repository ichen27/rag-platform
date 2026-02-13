# Data Narration Backend - Focus of the Day

## Quick Start

1) Install deps (recommend uv)
```
cd data_narration
uv pip install -r requirements.txt
```

2) Initialize vector DB from `data_narration/docs/*.txt`
```
python src/backend/initialize_txt_rag_database.py --docs-path ./data_narration/docs
```

3) Run server
```
python src/backend/app.py
```

Open http://localhost:5010

## Endpoints
- GET `/api/health` — server and RAG status
- GET `/api/rag/status` — detailed RAG status
- POST `/api/focus-of-the-day` — returns JSON card: overview, motivational_nudge, recommendations[], daily_drill, analytics_images[]
- GET `/analytics/<file>` — serves images from `data_narration/Analytics`

# data_narration backend
