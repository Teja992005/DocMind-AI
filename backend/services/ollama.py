from threading import Lock

import httpx

from backend.config import CPU_THREADS, OLLAMA_URL
from backend.errors import AppError


class Ollama:
    def __init__(self, transport=None):
        self.transport = transport
        self.inference_lock = Lock()

    def _request(self, method, path, timeout, **kwargs):
        try:
            with httpx.Client(base_url=OLLAMA_URL, transport=self.transport,
                              timeout=timeout, trust_env=False) as client:
                response = client.request(method, path, **kwargs)
                response.raise_for_status()
                return response.json()
        except httpx.TimeoutException as exc:
            raise AppError(504, "Ollama timed out. Try a smaller model or a shorter context.") from exc
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404 and path == "/api/chat":
                raise AppError(503, "Model missing. Pull the selected model with Ollama.") from exc
            raise AppError(502, "Ollama could not process the request.") from exc
        except (httpx.RequestError, ValueError) as exc:
            raise AppError(503, "Ollama is unavailable. Check that it is running on port 11434.") from exc

    def models(self):
        return [item["name"] for item in self._request("GET", "/api/tags", 3)["models"]]

    def chat(self, settings, messages, output_tokens):
        # Ollama runs local inference and reports token counts after generation.
        with self.inference_lock:
            return self._request("POST", "/api/chat", 300, json={
                "model": settings.model,
                "messages": messages,
                "stream": False,
                "options": {
                    "num_ctx": settings.context_window,
                    "temperature": settings.temperature,
                    "num_predict": output_tokens,
                    "num_thread": CPU_THREADS,
                    "num_gpu": 0,
                },
            })
