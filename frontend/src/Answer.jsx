import React from 'react';

const ms = value => value.toFixed(1) + ' ms';

export default function Answer({ result, label }) {
  const { debug, sources, answer } = result;
  const retrieval = debug.retrieval;
  return (
    <article className="answer">
      <div className="answer-heading"><h3>{label}</h3><span>{ms(debug.total_ms)}</span></div>
      <p className="response">{answer}</p>
      {sources.length > 0 && (
        <div className="sources" aria-label="Sources">
          {sources.map(source => <span key={source.chunk_id}>
            #{source.rank} · {source.filename} · p. {source.page}
          </span>)}
        </div>
      )}
      <details>
        <summary>Debug pipeline</summary>
        {retrieval && (
          <details>
            <summary>Retrieved context ({retrieval.chunks.length})</summary>
            {retrieval.chunks.length === 0 && <p>No indexed chunks were found.</p>}
            {retrieval.chunks.map(chunk => (
              <div className="chunk" key={chunk.chunk_id}>
                <strong>#{chunk.rank} · {chunk.filename} · p. {chunk.page}</strong>
                <div className="small muted">
                  Distance {chunk.distance.toFixed(4)} · similarity {chunk.similarity.toFixed(4)}
                  {' · '}{sources.some(source => source.chunk_id === chunk.chunk_id) ? 'Used in prompt' : 'Omitted from prompt'}
                </div>
                <p>{chunk.text}</p>
              </div>
            ))}
          </details>
        )}
        <dl className="metrics">
          <dt>Question</dt><dd>{debug.question}</dd>
          <dt>Model</dt><dd>{debug.model}</dd>
          {retrieval && <>
            <dt>Embedding dimensions</dt><dd>{retrieval.embedding_dimensions}</dd>
            <dt>First 10 values</dt><dd className="mono">{retrieval.embedding_preview.map(value => value.toFixed(6)).join(', ')}</dd>
            <dt>Embedding generation</dt><dd>{ms(retrieval.embedding_ms)}</dd>
            <dt>Vector search</dt><dd>{ms(retrieval.search_ms)}</dd>
          </>}
          <dt>LLM generation</dt><dd>{debug.messages.length ? ms(debug.generation_ms) : 'Skipped'}</dd>
          <dt>Total response</dt><dd>{ms(debug.total_ms)}</dd>
          <dt>Prompt tokens</dt><dd>{debug.prompt_tokens ?? 'Unavailable'}</dd>
          <dt>Completion tokens</dt><dd>{debug.completion_tokens ?? 'Unavailable'}</dd>
        </dl>
        <h4>Complete messages sent to Ollama</h4>
        {debug.messages.length ? debug.messages.map(message => (
          <div className="prompt-message" key={message.role}>
            <strong>{message.role}</strong><pre>{message.content}</pre>
          </div>
        )) : <p>No prompt was sent.</p>}
      </details>
    </article>
  );
}
