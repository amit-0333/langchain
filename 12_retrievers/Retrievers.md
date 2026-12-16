# Retrievers in LangChain

## 1. What is a Retriever?

A retriever is a component in LangChain that **fetches relevant documents from a data source** in response to a user's query.

- There are multiple types of retrievers
- All retrievers in LangChain are **Runnables** (they have `.invoke()` and can be used in chains)

```mermaid
flowchart LR
    Q{Query} --> R[Retriever]
    R -->|searches| D((Data Source))
    R -->|returns| Docs[[Documents]]
```

## Why do we need a Retriever?

An LLM only knows its training data. It doesn't know your private files or recent updates, and sending every document with each question is slow, costly and can exceed the context window. A retriever picks **only the relevant documents**.

```mermaid
flowchart LR
    A[All documents] --> R[Retriever]
    Q{Query} --> R
    R --> F[[Few relevant documents]] --> L[LLM]
```

## Why is it useful in RAG?

RAG = **Retrieval** (find information) + **Augmentation** (add it to the prompt) + **Generation** (LLM answers).

- **Grounded answers:** reduces hallucination, though it does not remove it
- **Up-to-date knowledge:** update the documents, no retraining needed
- **Lower cost:** only relevant text goes to the LLM
- **Traceable:** you can show which documents were used

If retrieval is poor, the answer is usually poor too, which is why different retrievers exist.

```mermaid
flowchart LR
    Q{Question} --> R[Retriever] --> C[[Context]]
    Q --> P[Prompt]
    C --> P --> L[LLM] --> A([Answer])
```

## 2. Types of Retrievers

Retrievers can be grouped in two ways:

```mermaid
flowchart TD
    R[Retrievers] --> A[By Data Source]
    R --> B[By Search Strategy]
    A --> A1[Wikipedia]
    A --> A2[Vector Store]
    A --> A3[Arxiv]
    B --> B1[MMR]
    B --> B2[Multi-Query]
    B --> B3[Contextual Compression]
```

## Common Setup (run this first)

```bash
pip install langchain-classic langchain-community langchain-openai langchain-chroma wikipedia
```

Set your `OPENAI_API_KEY` environment variable, then:

```python
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

docs = [
    Document(page_content="Chroma is a vector database for embeddings."),
    Document(page_content="Chroma stores embeddings and searches them."),
    Document(page_content="LangChain helps build LLM applications."),
    Document(page_content="Embeddings turn text into vectors."),
]
vector_store = Chroma.from_documents(docs, OpenAIEmbeddings(model="text-embedding-3-small"))
llm = ChatOpenAI(model="gpt-4o-mini")
```

## 3. Wikipedia Retriever

Queries the **Wikipedia API** to fetch relevant content for a given query.

```mermaid
flowchart LR
    Q["Query: 'ipl'"] --> API[Wikipedia API] --> A[Most relevant articles] --> D[[Document objects]]
```

```python
from langchain_community.retrievers import WikipediaRetriever  # pip install wikipedia

retriever = WikipediaRetriever(top_k_results=2, lang="en")
docs = retriever.invoke("Albert Einstein")
```

## 4. Vector Store Retriever

Searches a vector store using embeddings, returning the documents closest in meaning to the query.

```mermaid
flowchart LR
    D[Documents] --> E[Embedding model] --> V[(Vector Store)]
    Q{Query} --> E2[Embedding model] --> S[Similarity search]
    V --> S --> K[[Top k documents]]
```

```python
retriever = vector_store.as_retriever(search_kwargs={"k": 2})
docs = retriever.invoke("What is Chroma used for?")
```

**How it works:** documents are stored as embeddings, the query is embedded with the same model, and the top `k` closest documents are returned.

### Why not just use `similarity_search`?

With the default settings the search is **the same**. The difference is that a retriever is a **Runnable**, while a vector store is not.

```python
vector_store.similarity_search("query", k=3)                        # vector store method
vector_store.as_retriever(search_kwargs={"k": 3}).invoke("query")   # retriever
```

- Fits in chains with `|`
- Easy to swap with MMR or another retriever
- Can be passed into Multi-Query and Contextual Compression

**Weakness:** results can be very similar to each other, which MMR helps fix.

## 5. Maximal Marginal Relevance (MMR)

> How can we pick results that are not only relevant to the query but also different from each other?

MMR **reduces redundancy** in results while keeping **high relevance**.

**Problem with plain similarity search:** results may be very similar to each other, repeat the same info and lack diverse perspectives.

```mermaid
flowchart TD
    A[Fetch candidate documents] --> B[Pick the MOST relevant one]
    B --> C[Pick next: relevant AND least similar to those selected]
    C --> D{Got k documents?}
    D -->|No| C
    D -->|Yes| E[[Relevant + diverse results]]
```

**Similarity search vs MMR** (illustrative, query: *"What is Chroma?"*, k=2)

| Similarity search | MMR |
|---|---|
| Chroma is a vector database for embeddings. | Chroma is a vector database for embeddings. |
| Chroma stores embeddings and searches them. (repeat) | Embeddings turn text into vectors. (new info) |

**Use when:** documents overlap in meaning, or you want diverse context in a RAG pipeline.

```python
retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 3, "fetch_k": 10, "lambda_mult": 0.5},
)
```

| Parameter | Meaning |
|---|---|
| `k` | Number of documents returned |
| `fetch_k` | Number of candidates fetched before MMR picks from them |
| `lambda_mult` | 1 = relevance only, 0 = maximum diversity |

## 6. Multi-Query Retriever

> A single query might not capture all the ways information is phrased in your documents.

Example: *"How can I stay healthy?"* could mean what to eat, how often to exercise, or how to manage stress. Plain similarity search may miss documents that never use the word "healthy".

```mermaid
flowchart TD
    Q{Original query} --> L[LLM]
    L --> Q1[Sub-query 1]
    L --> Q2[Sub-query 2]
    L --> Q3[Sub-query 3]
    Q1 --> R[Base retriever]
    Q2 --> R
    Q3 --> R
    R --> M[Combine + remove duplicates]
    M --> D[[Final documents]]
```

```python
from langchain_classic.retrievers.multi_query import MultiQueryRetriever

retriever = MultiQueryRetriever.from_llm(
    retriever=vector_store.as_retriever(search_kwargs={"k": 3}),
    llm=llm,
)
```

## 7. Contextual Compression Retriever

Compresses documents **after retrieval**, keeping only the content relevant to the query.

```mermaid
flowchart LR
    Q{Query} --> B["Base retriever (FAISS, Chroma)"]
    B -->|N documents| C["Compressor (usually an LLM)"]
    C -->|relevant parts only| D[[Compressed documents]]
    C -.->|irrelevant content| X[Discarded]
```

**Example:** *"What is photosynthesis?"*

| Before compression | After compression |
|---|---|
| The Grand Canyon is a famous natural site. Photosynthesis is how plants convert light into energy. Many tourists visit every year. | Photosynthesis is how plants convert light into energy. |

**Use when:**
- Documents are long and contain mixed information
- You want to reduce context length for the LLM
- You want better answer accuracy in RAG

```python
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor

retriever = ContextualCompressionRetriever(
    base_compressor=LLMChainExtractor.from_llm(llm),
    base_retriever=vector_store.as_retriever(search_kwargs={"k": 5}),
)
```

## 8. More Retrievers

| Retriever | Use case |
|---|---|
| Arxiv Retriever | Fetching research papers |
| BM25 Retriever | Keyword-based search without embeddings |
| Ensemble Retriever | Combining keyword and semantic search (hybrid) |
| Parent Document Retriever | Matching small chunks but returning the larger parent for context |
| Self-Query Retriever | Turning a question into a search plus metadata filters |
| Time-Weighted Retriever | Favouring recently used or newer information |
| Multi-Vector Retriever | Storing several vectors per document, such as summaries |

## 9. Retriever in a RAG Chain

Because retrievers are Runnables, they plug into a chain with `|`. Swap `retriever` for any one above and the rest stays the same.

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

retriever = vector_store.as_retriever(search_kwargs={"k": 2})

prompt = ChatPromptTemplate.from_template(
    "Answer only from this context:\n{context}\n\nQuestion: {question}"
)

def join_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

chain = (
    {"context": retriever | join_docs, "question": RunnablePassthrough()}
    | prompt | llm | StrOutputParser()
)
print(chain.invoke("What is Chroma?"))
```

## Quick Revision

| Problem | Use |
|---|---|
| Need Wikipedia knowledge | Wikipedia Retriever |
| Search my own documents | Vector Store Retriever |
| Results are repetitive | MMR |
| Query is vague or broad | Multi-Query |
| Documents have too much noise | Contextual Compression |

> **Setup note:** in LangChain 1.0+, Multi-Query and Contextual Compression are imported from `langchain_classic` (`pip install langchain-classic`).