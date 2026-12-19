# Project Progress

Updated: 2026-10-02

## Goal
Build Second Brain: a local-first research workspace that indexes literature, answers questions with source locations, explores bibliometrics, and helps researchers prepare editable manuscript drafts using Ollama.

## Current App
- Streamlit workspace with Home, Library, Ask Library, and Page Builder views. UI is English; manuscript language follows the prompt.
- Local persistent SQLite index, bibliographic metadata, and autosaved drafts; source files and database live under `data/`.
- Supports PDF, DOCX, XLSX, PPTX, common image formats, TXT, and CSV.
- Qwen-VL handles images, scanned PDF pages, and optionally visual PDF pages. Office text, tables, and spreadsheet chart values are extracted structurally.
- Chat and section drafting use a separately configurable local text model and include file/page/sheet/slide source labels.
- Draft sections can be edited beside a page preview and exported to DOCX.
- Semantic search uses the configured Ollama embedding model; keyword search remains available when embeddings are not installed.
- Library filters include full text, year, and affiliation country; bibliometrics include publication trends, author keywords, country counts, and an affiliation centroid map.
- Affiliation countries are detected heuristically from first-page text and can be manually verified in the Library metadata editor.

## Environment
- Python 3.12 x64 in `.venv`.
- Dependencies are listed in `requirements.txt` for Streamlit, PDF extraction, Office formats, and PDF rendering.
- Local Ollama models detected: `qwen3:8b`, `qwen3-vl:8b`, and `freehuntx/qwen3-coder:8b`.
- No embedding model was installed during the prototype work; keyword fallback is enabled. Install `nomic-embed-text` for semantic retrieval.
- 16 unit tests cover Office/PDF extraction, vision routing, metadata inference, filters, autosave, and local library persistence. All four app views pass AppTest.

## Run
From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Then open `http://localhost:8501`.

## Ollama Status
Detected local models: `qwen3:8b`, `qwen3-vl:8b`, and `freehuntx/qwen3-coder:8b`. An embedding model is not installed, so keyword search remains active until one is added.

## Next Steps
1. Install an embedding model and compare semantic retrieval with keyword search on the local literature set.
2. Review heuristic affiliation-country and keyword metadata before publication-quality analysis.
3. Add citation-style export and a true paginated WYSIWYG Word editor.
4. Initialize/publish a Git repository after confirming which code and sample files should be public; `Referensi/` is ignored to protect papers.
