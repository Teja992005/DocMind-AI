import React from 'react';

export default function Settings({ settings, setSettings, models, refresh }) {
  const installed = models?.installed.includes(settings.model);
  const status = !models ? 'Checking Ollama…' : installed ? 'Model available' :
    models.available ? 'Selected model missing' : 'Ollama unavailable';

  function numberField(name, label, min, max, step = 1) {
    return (
      <label>{label}<input type="number" min={min} max={max} step={step} required
        value={settings[name]} onChange={event => setSettings({
          ...settings, [name]: event.target.value,
        })} /></label>
    );
  }

  return (
    <details className="settings">
      <summary title={status}>
        <span className={'dot ' + (installed ? 'online' : '')} aria-hidden="true" /> Settings
      </summary>
      <div className="setting-fields">
        <label>Model
          <select value={settings.model} onChange={event =>
            setSettings({ ...settings, model: event.target.value })}>
            {(models?.supported || ['qwen2.5:3b', 'qwen2.5:1.5b']).map(model =>
              <option key={model}>{model}</option>)}
          </select>
        </label>
        <div className="setting-numbers">
          {numberField('top_k', 'Top-k', 1, 10)}
          {numberField('temperature', 'Temperature', 0, 2, 0.1)}
          {numberField('context_window', 'Context window', 512, 4096)}
        </div>
        <div className="model-status" role="status">
          <span className={'dot ' + (installed ? 'online' : '')} />{status}
          <button type="button" className="text-button" onClick={refresh}>Refresh</button>
        </div>
        {models?.available && !installed && <p className="small">Run <code>ollama pull {settings.model}</code>.</p>}
        {models?.detail && <p className="small">{models.detail}</p>}
      </div>
    </details>
  );
}
