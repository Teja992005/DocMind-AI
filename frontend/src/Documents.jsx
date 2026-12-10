import React from 'react';

export default function Documents({ items, onUpload, onDelete, busy, status }) {
  return (
    <aside className="sidebar">
      <div className="brand"><span className="mark" aria-hidden="true">D</span> DocMind AI</div>
      <section className="library" aria-label="Documents">
        <div className="section-heading"><h2>Documents</h2><span>{items.length}</span></div>
        <label className="upload">
          <span aria-hidden="true">＋</span> Upload document
          <input aria-label="Upload document" type="file" accept=".pdf,.txt" disabled={busy}
            onChange={event => {
              const file = event.target.files[0];
              event.target.value = '';
              if (file) onUpload(file);
            }} />
        </label>
        <p className="muted small">PDF or UTF-8 TXT · up to 20 MiB</p>
        <p className="small" role="status">{status}</p>
        <ul className="documents">
          {items.map(doc => (
            <li key={doc.document_id}>
              <div className="file-info">
                <strong title={doc.filename}>{doc.filename}</strong>
                <span>{doc.pages} pages · {doc.chunks} chunks</span>
              </div>
              <button className="icon-button" type="button" disabled={busy}
                aria-label={'Delete ' + doc.filename} onClick={() => onDelete(doc.document_id)}>×</button>
            </li>
          ))}
        </ul>
      </section>
    </aside>
  );
}
