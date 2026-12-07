# RAG Primer

Retrieval-Augmented Generation (RAG) combines a retriever with a large language model.
Documents are split into chunks, each chunk is converted to an embedding vector, and
vectors are stored in a vector database. At question time, the query is embedded, the
most similar chunks are retrieved, and the LLM answers using only that context.

## Why RAG?
RAG reduces hallucinations, keeps answers grounded in your private data, and avoids
expensive fine-tuning. Updating knowledge only requires re-indexing documents.

## Evaluation
Common retrieval metrics are context recall and context precision. Generation can be
judged for faithfulness and answer relevancy.
