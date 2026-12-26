import { useState } from "react";
import "./App.css";

const API = "http://127.0.0.1:8000";

async function readResponse(response) {
  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    const message =
      typeof data.detail === "string"
        ? data.detail
        : "Request failed. Check that the backend is running.";
    throw new Error(message);
  }

  return data;
}

export default function App() {
  const [file, setFile] = useState(null);
  const [documentInfo, setDocumentInfo] = useState(null);
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");

  async function uploadDocument() {
    if (!file || busy) return;

    setBusy("upload");
    setError("");
    setDocumentInfo(null);
    setAnswer(null);

    try {
      const formData = new FormData();
      formData.append("file", file);

      const response = await fetch(`${API}/upload`, {
        method: "POST",
        body: formData,
      });

      setDocumentInfo(await readResponse(response));
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy("");
    }
  }

  async function askQuestion(event) {
    event.preventDefault();
    if (!documentInfo || !question.trim() || busy) return;

    setBusy("ask");
    setError("");
    setAnswer(null);

    try {
      const response = await fetch(`${API}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          document_id: documentInfo.document_id,
          question: question.trim(),
        }),
      });

      setAnswer(await readResponse(response));
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy("");
    }
  }

  function selectFile(event) {
    setFile(event.target.files?.[0] ?? null);
    setDocumentInfo(null);
    setAnswer(null);
    setError("");
  }

  return (
    <div className="app">
      <header className="app-header">
        <div className="brand-mark" aria-hidden="true">AI</div>
        <div>
          <h1>Document Assistant</h1>
          <p>Ask questions about a PDF and inspect the supporting passages.</p>
        </div>
        <span className="local-label">Local RAG · Qwen</span>
      </header>

      <main className="workspace">
        <section className="panel document-panel">
          <h2>Document</h2>
          <p className="muted">Upload a text-based PDF (up to 10 MB).</p>

          <label className="file-picker">
            <span>{file ? file.name : "Choose a PDF file"}</span>
            <input
              type="file"
              accept=".pdf,application/pdf"
              onChange={selectFile}
              disabled={Boolean(busy)}
            />
          </label>

          <button
            className="primary-button"
            type="button"
            onClick={uploadDocument}
            disabled={!file || Boolean(busy)}
          >
            {busy === "upload" ? "Indexing document…" : "Upload and index"}
          </button>

          {documentInfo && (
            <div className="document-status" role="status">
              <strong>✓ Indexed successfully</strong>
              <span className="filename">{documentInfo.filename}</span>
              <div className="stats">
                <div><b>{documentInfo.pages}</b><span>Pages</span></div>
                <div><b>{documentInfo.total_chunks}</b><span>Chunks</span></div>
              </div>
            </div>
          )}
        </section>

        <section className="panel answer-panel">
          <h2>Ask a question</h2>

          <form onSubmit={askQuestion}>
            <label htmlFor="question" className="sr-only">Your question</label>
            <textarea
              id="question"
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              placeholder="What are the key requirements in this document?"
              rows={3}
              maxLength={2000}
              disabled={!documentInfo || Boolean(busy)}
            />
            <button
              type="submit"
              className="primary-button"
              disabled={!documentInfo || !question.trim() || Boolean(busy)}
            >
              {busy === "ask" ? "Generating answer…" : "Ask document"}
            </button>
          </form>

          {!documentInfo && (
            <p className="muted empty-state">Upload and index a PDF to start asking questions.</p>
          )}

          {busy === "ask" && (
            <p className="muted" role="status">Retrieving passages and running the local model. This may take a moment.</p>
          )}

          {error && <p role="alert" className="error">{error}</p>}

          {answer && (
            <div className="result" aria-live="polite">
              <h3>Answer</h3>
              <p className="answer-text">{answer.answer}</p>
              <div className="source-heading">
                <h3>Retrieved passages</h3>
                <span>{answer.sources?.length ?? 0} sources</span>
              </div>
              {answer.sources?.map((source, index) => (
                <details className="source" key={source.chunk_id ?? index}>
                  <summary>
                    <span>Chunk {source.chunk_id ?? index + 1}</span>
                    <span className="score">
                      Similarity {Number(source.similarity).toFixed(3)}
                    </span>
                  </summary>
                  <p>{source.text}</p>
                </details>
              ))}
              <p className="muted small">Check the generated answer against the source passages.</p>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
