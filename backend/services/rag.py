from time import perf_counter

from backend.services.prompt import build_prompt, check_budget, output_budget
from backend.services.retrieval import retrieve

INSUFFICIENT = "The documents contain insufficient information to answer this question."


class Chat:
    def __init__(self, ollama, embedder, database):
        self.ollama = ollama
        self.embedder = embedder
        self.database = database

    def normal(self, request):
        started = perf_counter()
        messages = [{"role": "user", "content": request.question}]
        check_budget(messages, request.context_window)
        return self._answer(request, started, messages)

    def rag(self, request):
        started = perf_counter()
        retrieval = retrieve(request.question, request.top_k, self.embedder, self.database)
        messages, sources = build_prompt(request.question, retrieval["chunks"], request.context_window)
        return self._answer(request, started, messages, retrieval, sources)

    def compare(self, request):
        # Run the two modes in order to avoid competing for CPU and RAM.
        normal = self.normal(request)
        rag = self.rag(request)
        return {"normal": normal, "rag": rag}

    def _answer(self, request, started, messages, retrieval=None, sources=()):
        generation_ms = 0
        result = {}
        answer = INSUFFICIENT
        if retrieval is None or sources:
            generating = perf_counter()
            result = self.ollama.chat(request, messages, output_budget(request.context_window))
            generation_ms = (perf_counter() - generating) * 1000
            answer = result["message"]["content"]
        else:
            messages = []
        return {
            "answer": answer, "sources": sources,
            "debug": {
                "question": request.question, "model": request.model, "messages": messages,
                "retrieval": retrieval, "generation_ms": generation_ms,
                "total_ms": (perf_counter() - started) * 1000,
                "prompt_tokens": result.get("prompt_eval_count"),
                "completion_tokens": result.get("eval_count"),
            },
        }
