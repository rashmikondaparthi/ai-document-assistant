# AI-Powered Document Assistant

A full-stack Retrieval-Augmented Generation (RAG)
application that allows users to upload PDF documents,
ask questions and receive answers supported by
relevant document passages.

## Features

- PDF upload and text extraction
- Document chunking using LangChain
- Local sentence embeddings
- FAISS semantic similarity search
- Local LLM-powered answer generation
- React user interface
- Retrieved source passages and similarity scores
- Input validation and error handling

## Technology Stack

- Backend: Python, FastAPI, Pydantic
- Frontend: React.js, JavaScript, CSS, Vite
- Document Processing: PyPDF, LangChain
- Embeddings: Sentence Transformers (all-MiniLM-L6-v2)
- Vector Search: FAISS
- Language Model: Qwen 2.5 through Ollama

## Architecture

PDF Upload
    -> Text Extraction
    -> Text Chunking
    -> Embedding Generation
    -> FAISS Indexing
    -> Semantic Retrieval
    -> LLM Answer Generation
    -> React User Interface

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | / | Application status |
| POST | /upload | Upload and index PDF |
| POST | /search | Retrieve relevant passages |
| POST | /ask | Generate document-based answers |

## Running Locally (Windows)

### Backend

    python -m venv venv
    .\venv\Scripts\python.exe -m pip install -r requirements.txt
    .\venv\Scripts\python.exe -m uvicorn main:app --reload

### Local Language Model

Install Ollama and run:

    ollama pull qwen2.5:1.5b

Keep the Ollama application running.

### Frontend

    cd frontend
    npm install
    npm run dev

Frontend: http://localhost:5173
Backend API: http://127.0.0.1:8000
API Documentation: http://127.0.0.1:8000/docs

## Current Limitations

- Document indexes are stored in memory.
- Scanned PDFs require OCR support.
- AI answers should be verified against source passages.
- This is a local demonstration, not a production deployment.

## Future Enhancements

- Claude API integration
- AWS S3 document storage
- Persistent document and vector storage
- User authentication
- Automated testing and CI/CD
