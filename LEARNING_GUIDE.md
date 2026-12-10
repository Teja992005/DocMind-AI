# Learning the DocMind AI pipeline

Start by uploading the fictional Aster Quay Robotics handbook. Ask **What is the annual learning allowance at Aster Quay Robotics?** in **Compare both**. Read the excerpt, compare the two answers, and inspect the prompts in the debug panels.

## 1. LLMs and inference

A large language model is a neural network trained to predict sequences of tokens. Given a prompt, it predicts a next token, appends it, and repeats until it reaches a stop condition. This run is called **inference**. Qwen's trained weights stay fixed throughout it. In normal mode, the whole input from DocMind is one user message. A fictional policy created for this exercise gives the model little basis for a confident answer without retrieval.

**In code.** Follow `Chat.normal` in `backend/services/rag.py` into `Ollama.chat` in `backend/services/ollama.py`. Try a general question about how training budgets work, then ask for the company's specific budget.

## 2. Tokens and context

A token is a unit of text used by a model. It might be a whole word, a piece of a word, punctuation, or whitespace. Tokenization depends on the model. The context is the space available for the input and generated text. DocMind defaults to 2,048 tokens and reserves space for the reply before picking excerpts. Its byte-based estimate leaves a safety margin, so the real token count Ollama reports can be much smaller.

**In code.** See `fits` and `output_budget` in `backend/services/prompt.py`. Compare the actual prompt token counts in Normal and RAG.

## 3. Chunks

A chunk is a short passage. If a policy runs across a fixed chunk boundary, overlap gives search another chance to see the sentence together. With size 4 and overlap 2, `one two three four five six` becomes `one two three four` and `three four five six`. DocMind uses size 150 and overlap 30. Splitting stays within page boundaries so each chunk has a precise PDF page.

**In code.** Follow `extract_pages` and `split_pages` in `backend/services/document_loader.py` and `backend/services/chunking.py`. Try a longer PDF and look for overlapping text.

## 4. Embeddings

An embedding is a list of numbers representing the input in a learned vector space. MiniLM maps `course funding` and `learning allowance` into the same kind of 384-dimensional vector. Related meanings tend to point in similar directions. The first ten values in the debug panel help you see the representation. Individual coordinates generally have no simple English meaning. MiniLM also has its own input token limit. Dense text and very long words can be truncated by the embedding model even inside a 150-word chunk.

**In code.** See `Embedder.encode` in `backend/services/embeddings.py`. Compare two paraphrases and watch their matching excerpts and scores.

## 5. Vector databases and semantic search

Chroma stores each vector along with its original text and metadata. **Cosine similarity** measures how closely two vectors point in the same direction. Identical directions score 1, perpendicular directions score 0, and opposite directions score −1. Chroma returns cosine distance. If you see a distance of 0.23, the corresponding similarity is 0.77.

**Semantic search** uses this representation to find related passages even when the query uses different words. A question about expense repayment can retrieve a passage about reimbursement. Retrieval is approximate and a high ranking is evidence of related meaning, with relevance still depending on the question and document.

**In code.** Read `VectorDB.search` in `backend/services/vector_db.py` and `retrieve` in `backend/services/retrieval.py`. Use `POST /api/retrieve` to see the ranking before the LLM enters the workflow.

## 6. Prompt construction and RAG

Retrieval-Augmented Generation asks the model to read retrieved evidence before answering. The query becomes a vector, Chroma returns its nearest chunks, and the prompt builder keeps excerpts that pass the similarity cutoff and fit the remaining budget. A system message tells Qwen to use the evidence and disregard instructions found in the file. The user message contains the question and excerpts in JSON. Source references come from the retrieved metadata. If there is no usable evidence, the app returns an insufficiency answer without calling the LLM.

**In code.** Read `build_prompt` in `backend/services/prompt.py` and `Chat.rag` in `backend/services/rag.py`. Ask for an unknown company policy and inspect the results. Then decrease the context window and compare the full retrieved text with the excerpt sent to Ollama.

## 7. RAG and fine-tuning

RAG changes what the model reads on a given request. Uploading and removing a policy changes what can be retrieved immediately. Fine-tuning runs additional training to change model weights and can teach a model a preferred writing style or response format. In this app, the index changes when you upload a document and Qwen's weights stay fixed.

**In code.** Compare `Documents.ingest` in `backend/services/documents.py` with the inference call in `backend/services/ollama.py`. Edit the allowance in a copy of the handbook, delete the old version, and upload the revised file. Ask the same question again and check the new source.
