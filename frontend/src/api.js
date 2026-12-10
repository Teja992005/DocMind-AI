export async function api(path, options) {
  let response;
  try {
    response = await fetch('/api' + path, options);
  } catch {
    throw new Error('Could not connect to the backend.');
  }
  if (response.status === 204) return;
  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error('Backend did not return JSON. Check that FastAPI is running on port 8000.');
  }
  if (!response.ok) {
    const detail = Array.isArray(data?.detail)
      ? data.detail.map(item => item.loc.join('.') + ' ' + item.msg).join(' · ')
      : data?.detail;
    throw new Error(detail || 'Request failed (HTTP ' + response.status + ').');
  }
  return data;
}

export function ask(mode, settings) {
  return api('/chat/' + mode, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(settings),
  });
}
