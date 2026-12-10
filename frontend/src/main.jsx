import React, { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { api, ask } from './api';
import Documents from './Documents';
import Settings from './Settings';
import Answer from './Answer';
import './styles.css';

const MODES = { normal: 'Normal LLM', rag: 'RAG', compare: 'Compare both' };

function App() {
  const [documents, setDocuments] = useState([]);
  const [models, setModels] = useState(null);
  const [settings, setSettings] = useState({
    model: 'qwen2.5:3b', top_k: 3, temperature: 0.2, context_window: 2048,
  });
  const [mode, setMode] = useState('rag');
  const [question, setQuestion] = useState('');
  const [history, setHistory] = useState([]);
  const [docBusy, setDocBusy] = useState(false);
  const [docStatus, setDocStatus] = useState('');
  const [chatBusy, setChatBusy] = useState(false);
  const [error, setError] = useState('');

  async function refreshModels() {
    try {
      setModels(await api('/models'));
    } catch (failure) {
      setModels({ installed: [], available: false, detail: failure.message });
    }
  }

  useEffect(() => {
    api('/documents').then(setDocuments).catch(failure => setDocStatus(failure.message));
    refreshModels();
  }, []);

  async function upload(file) {
    setDocBusy(true);
    setDocStatus('Indexing ' + file.name + '…');
    try {
      const body = new FormData();
      body.append('file', file);
      const doc = await api('/documents/upload', { method: 'POST', body });
      setDocuments(items => [...items, doc].sort((a, b) => a.filename.localeCompare(b.filename)));
      setDocStatus(doc.filename + ' indexed. ' + doc.pages + ' pages, ' + doc.chunks +
        ' chunks, ' + doc.embedding_dimensions + ' dimensions, ' + doc.processing_ms.toFixed(1) + ' ms.');
    } catch (failure) {
      setDocStatus(failure.message);
    } finally {
      setDocBusy(false);
    }
  }

  async function remove(id) {
    const doc = documents.find(item => item.document_id === id);
    if (!window.confirm('Delete ' + doc.filename + ' and its embeddings?')) return;
    setDocBusy(true);
    try {
      await api('/documents/' + id, { method: 'DELETE' });
      setDocuments(items => items.filter(item => item.document_id !== id));
      setDocStatus('Deleted ' + doc.filename + '.');
    } catch (failure) {
      setDocStatus(failure.message);
    } finally {
      setDocBusy(false);
    }
  }

  async function submit(event) {
    event.preventDefault();
    const text = question.trim();
    if (!text || chatBusy) return;
    setError('');
    setChatBusy(true);
    try {
      const result = await ask(mode, {
        question: text, model: settings.model, top_k: Number(settings.top_k),
        temperature: Number(settings.temperature), context_window: Number(settings.context_window),
      });
      setHistory(items => [...items, { question: text, mode, result }]);
      setQuestion('');
    } catch (failure) {
      setError(failure.message);
    } finally {
      setChatBusy(false);
    }
  }

  return (
    <div className="layout">
      <Documents items={documents} onUpload={upload} onDelete={remove} busy={docBusy} status={docStatus} />
      <main>
        <form onSubmit={submit} className="workspace">
          <header className="toolbar">
            <div className="modes" role="group" aria-label="Chat mode">
              {Object.entries(MODES).map(([key, label]) => (
                <button type="button" key={key} aria-pressed={key === mode}
                  onClick={() => setMode(key)}>{label}</button>
              ))}
            </div>
            <Settings settings={settings} setSettings={setSettings} models={models} refresh={refreshModels} />
          </header>
          <section className="conversation" aria-label="Conversation" aria-busy={chatBusy}>
            {!history.length && (
              <div className="empty">
                <h1>Ask your documents</h1>
                <p>Upload a PDF or TXT file, then ask a question. Open the debug panel to follow retrieval and see the prompt Ollama received.</p>
              </div>
            )}
            {history.map((turn, index) => (
              <section className="turn" key={index}>
                <p className="question">{turn.question}</p>
                {turn.mode === 'compare' ? (
                  <div className="comparison">
                    <Answer label={MODES.normal} result={turn.result.normal} />
                    <Answer label={MODES.rag} result={turn.result.rag} />
                  </div>
                ) : <Answer label={MODES[turn.mode]} result={turn.result} />}
              </section>
            ))}
          </section>
          <div className="composer">
            {error && <p className="error" role="alert">{error}</p>}
            <label htmlFor="question">Your question</label>
            <div className="composer-row">
              <textarea id="question" placeholder="What would you like to learn?" rows="2"
                value={question} required maxLength={4000} disabled={chatBusy}
                onChange={event => setQuestion(event.target.value)} />
              <button className="primary" disabled={chatBusy || !question.trim()}>Send</button>
            </div>
            {chatBusy && <p className="small muted" role="status">Processing locally…</p>}
          </div>
        </form>
      </main>
    </div>
  );
}

createRoot(document.getElementById('root')).render(<App />);
