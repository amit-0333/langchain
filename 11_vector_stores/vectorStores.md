# 🧠 Vector Stores in LangChain

> Notes-driven guide: **Why** vector stores → **What** they are → **Store vs Database** → **LangChain** → **Chroma** → **Code**.
> Every section follows the original class notes, extended with diagrams, runnable code and pitfalls.

![Python](https://img.shields.io/badge/python-3.10+-blue)
![LangChain](https://img.shields.io/badge/LangChain-framework-green)
![Chroma](https://img.shields.io/badge/Chroma-vector%20store-orange)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

## 📑 Contents

| # | Section | Notes page |
|---|---------|-----------|
| 1 | [Why Vector Stores?](#1--why-vector-stores) | *Why Vector Stores?* |
| 2 | [What are Vector Stores?](#2--what-are-vector-stores) | *What are Vector Stores* |
| 3 | [Vector Store vs Vector Database](#3--vector-store-vs-vector-database) | *Vector Store Vs Vector Database* |
| 4 | [Vector Stores in LangChain](#4--vector-stores-in-langchain) | *Vector Stores in LangChain* |
| 5 | [Chroma Vector Store](#5--chroma-vector-store) | *Chroma Vector Store* |
| 6 | [Code](#6--code) | *Code* |
| 7 | [Pitfalls](#7--common-pitfalls) · [Cheat sheet](#8--cheat-sheet) · [Setup](#9--setup--project-structure) | Bonus |

---

## 1. 🤔 Why Vector Stores?

### The setup: a movie recommendation system

Suppose you have a movie catalogue, and a library of movie posters/covers.

| Movie id | Movie name | Director | Actor | Genre | Release Date | Outcome |
|---|---|---|---|---|---|---|
| M001 | 3 Idiots | Raju Hirani | Aamir Khan | Drama, Romance | 2009 | Super Hit |
| M002 | Chennai Express | Rohit Shetty | Shah Rukh Khan | Romance, Comedy | 2014 | Super Hit |
| M003 | Inception | C Nolan | L Di Caprio | Thriller, Sci-Fi | 2009 | Blockbuster |
| M004 | Stree | Amar Kaushik | Rajkumar Rao | Horror, Comedy | 2019 | Hit |

### The problem

A SQL / keyword query handles **exact matches**:

```sql
SELECT * FROM movies WHERE genre LIKE '%Comedy%';
```

But it **cannot** answer meaning-based questions:

- *"Movies similar to Inception"*
- *"A funny movie with a ghost story"*
- *"Posters that look like this one"* (images have no columns to filter on)

> **Similarity and meaning are not columns.**

### The idea: turn everything into a vector

An **embedding model** converts any data (text, image, audio) into a fixed-length list of numbers: a **vector**. Here, a **512-dimensional** vector:

```mermaid
flowchart LR
    A["🎬 Movie / Poster / Text"] --> B["🤖 Embedding Model"]
    B --> C["🔢 512-dim vector"]
```

```
Item 1 → [0.32, 0.63, 0.13, 0.45, 0.0, 0.1, ......, 0.78, 0.99]
Item 2 → [0.44, 0.61, 0.0 , 0.91, 0.0, 0.99, ......, 0.91, 0.99]
           └──────────────── 512 numbers ────────────────┘
```

Now we can **compare the two vectors with a similarity measure**.

### Comparing vectors

Think of each vector as an arrow from the origin. **The smaller the angle between two arrows, the more similar the items.**

![Vector similarity](assets/vector-similarity.svg)

| Measure | Formula | Reading |
|---|---|---|
| **Cosine similarity** | `(A·B) / (‖A‖‖B‖)` | Compares direction. Closer to **1** = more similar |
| **Euclidean (L2) distance** | `√Σ(Aᵢ−Bᵢ)²` | Straight-line gap. **Smaller** = more similar |
| **Dot product** | `Σ AᵢBᵢ` | Direction + magnitude. **Larger** = more similar |

Quick intuition in code:

```python
import numpy as np

a = np.array([0.32, 0.63, 0.13, 0.45])
b = np.array([0.44, 0.61, 0.00, 0.91])

cosine = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
print(round(cosine, 3))   # closer to 1 → more similar
```

### The next problem: scale

Comparing one query with **millions** of vectors by brute force is slow, and we still need persistence, metadata and updates.

👉 **That's what a vector store is built for.**

---

## 2. 📦 What are Vector Stores?

> A **vector store** is a system designed to **store and retrieve data represented as numerical vectors**.

### Key features

| # | Feature | Meaning |
|---|---|---|
| 1 | **Storage** | Keeps vectors **and their associated metadata**, whether **in-memory** (quick lookups) or **on-disk** (durability, large-scale use) |
| 2 | **Similarity Search** | Retrieves the vectors **most similar to a query vector** |
| 3 | **Indexing** | A data structure or method enabling **fast similarity search on high-dimensional vectors** (e.g. **approximate nearest neighbor** lookups) |
| 4 | **CRUD Operations** | Manage the data lifecycle: add new vectors, read them, update existing entries, remove outdated ones |

### How it fits together

```mermaid
flowchart TB
    subgraph IN["📥 Ingestion (offline)"]
        D1["Documents"] --> D2["Split into chunks"] --> D3["Embedding model"] --> VS[("Vector Store<br/>vectors + metadata + index")]
    end
    subgraph Q["🔎 Query (online)"]
        Q1["User query"] --> Q2["Embedding model"] --> Q3["Similarity search<br/>top-k"]
        VS --> Q3 --> Q4["Relevant documents"]
    end
```

### Indexing, in one minute

| Approach | Idea | Trade-off |
|---|---|---|
| **Flat / brute force** | Compare the query against *every* vector | Exact, but slow at scale |
| **ANN** (HNSW, IVF, …) | Search a smart structure (graph / clusters) and visit only a small fraction of vectors | Much faster, tiny accuracy loss |

Chroma uses **HNSW** (a graph-based ANN index) by default.

### Use cases

1. 🔍 **Semantic Search**
2. 🤖 **RAG** (Retrieval-Augmented Generation)
3. 🎬 **Recommender Systems**
4. 🖼️ **Image / Multimedia search**

---

## 3. ⚖️ Vector Store vs Vector Database

### 🗃️ Vector Store
- Typically a **lightweight library or service** focused on **storing vectors (embeddings) and performing similarity search**
- May **not** include traditional database features such as **transactions, rich query languages, or role-based access control**
- **Ideal for prototyping and smaller-scale applications**
- **Example: FAISS**, where you store vectors and query them by similarity, but **handle persistence and scaling separately**

### 🏢 Vector Database
- A **full-fledged database system** designed to store and query vectors
- Offers additional "database-like" features:
  - Distributed architecture for **horizontal scaling**
  - **Durability and persistence** (replication, backup/restore)
  - **Metadata handling** (schemas, filters)
  - Potential for **ACID or near-ACID** guarantees
  - **Authentication/authorization** and more advanced security
- **Geared for production** environments with significant scaling and large datasets

### Side by side

| Aspect | Vector Store | Vector Database |
|---|---|---|
| Nature | Lightweight library / service | Full database system |
| Transactions, RBAC | Usually absent | Available |
| Scaling | Handled by you | Distributed, horizontal |
| Persistence | Manual | Built-in, replication, backup |
| Best for | Prototypes, small scale | Production, large datasets |
| Examples | FAISS | Pinecone, Weaviate, Qdrant, Milvus |

> 💡 Every vector database is a vector store, but not every vector store is a database.
> Chroma sits in the middle: it's described as a **lightweight, open-source vector database**.

### Which backend should I pick?

| Backend | Type | Best when |
|---|---|---|
| **FAISS** | Library | Local experiments, you manage persistence yourself |
| **Chroma** | Lightweight open-source DB | Local dev, small to medium production |
| **Qdrant / Weaviate** | Vector DB (self-host or cloud) | Rich filtering, scaling needs |
| **Pinecone** | Managed cloud vector DB | You want zero infrastructure |

---

## 4. 🔗 Vector Stores in LangChain

- **Supported stores:** LangChain integrates with multiple vector stores (**FAISS, Pinecone, Chroma, Qdrant, Weaviate**, etc.), giving you flexibility in scale, features and deployment.
- **Common interface:** A **uniform Vector Store API** lets you swap one backend (e.g. FAISS) for another (e.g. Pinecone) **with minimal code changes**.
- **Metadata handling:** Most vector stores in LangChain let you attach **metadata** (e.g. timestamps, authors) to each document, enabling **filter-based retrieval**.

```mermaid
flowchart LR
    APP["Your App"] --> LC["LangChain<br/>VectorStore API"]
    LC --> F["FAISS"]
    LC --> P["Pinecone"]
    LC --> C["Chroma"]
    LC --> Q["Qdrant"]
    LC --> W["Weaviate"]
```

### The core API

| Method | Purpose |
|---|---|
| `from_documents(...)` or `from_texts(...)` | **Create** a store from documents / raw texts |
| `add_documents(...)` or `add_texts(...)` | **Add** items to an existing store |
| `similarity_search(query, k=...)` | **Retrieve** the top-`k` most similar items |
| **Metadata-Based Filtering** | Narrow results using `filter={...}` |

---

## 5. 🎨 Chroma Vector Store

> **Chroma** is a lightweight, **open-source vector database** especially friendly for **local development** and **small- to medium-scale production** needs.

### Chroma tenancy and DB hierarchy

```mermaid
flowchart TB
    T["🏢 Tenant"] --> DB1["🗄️ Database"]
    T --> DB2["🗄️ Database"]
    DB1 --> C1["📚 Collection"]
    DB1 --> C2["📚 Collection"]
    DB2 --> C3["📚 Collection"]
    DB2 --> C4["📚 Collection"]
    C1 --> A1["📄 Doc"] & A2["📄 Doc"]
    C2 --> A3["📄 Doc"] & A4["📄 Doc"]
    C3 --> A5["📄 Doc"] & A6["📄 Doc"]
    C4 --> A7["📄 Doc"] & A8["📄 Doc"]
```

| Level | Meaning |
|---|---|
| **Tenant** | Top-level isolation (organization / user) |
| **Database** | Logical group of collections |
| **Collection** | Like a table; this is what `collection_name` refers to in LangChain |
| **Doc** | One record: embedding + text + metadata |

---

## 6. 💻 Code

> ✅ All snippets below were executed against `langchain-chroma` and work as written.

### Install

```bash
pip install langchain langchain-core langchain-community langchain-chroma langchain-openai
```

### 1️⃣ Create documents (with metadata)

```python
from langchain_core.documents import Document

docs = [
    Document(page_content="Virat Kohli is one of the most successful batsmen in IPL history.",
             metadata={"team": "Royal Challengers Bangalore"}),
    Document(page_content="Rohit Sharma is the most successful captain in IPL history.",
             metadata={"team": "Mumbai Indians"}),
    Document(page_content="MS Dhoni is famous for his calm captaincy and finishing games.",
             metadata={"team": "Chennai Super Kings"}),
    Document(page_content="Jasprit Bumrah is considered one of the best death-over bowlers.",
             metadata={"team": "Mumbai Indians"}),
]
```

### 2️⃣ Create the vector store

```python
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings   # or HuggingFaceEmbeddings

vector_store = Chroma(
    embedding_function=OpenAIEmbeddings(),
    persist_directory="my_chroma_db",   # saved on disk
    collection_name="sample",           # min 3 characters
)
```

Or in one step with `from_documents`:

```python
vector_store = Chroma.from_documents(
    docs, OpenAIEmbeddings(),
    persist_directory="my_chroma_db", collection_name="sample",
)
```

### 3️⃣ Add documents (**C**reate)

```python
ids = vector_store.add_documents(docs)   # returns the generated ids
```

### 4️⃣ View data (**R**ead)

```python
vector_store.get(include=["embeddings", "documents", "metadatas"])
```

### 5️⃣ Similarity search

```python
results = vector_store.similarity_search("Who among these is a bowler?", k=2)
for r in results:
    print(r.page_content, "|", r.metadata)

# with scores
vector_store.similarity_search_with_score("Who among these is a bowler?", k=2)
```

### 6️⃣ Metadata-based filtering

```python
vector_store.similarity_search(
    query="captain",
    k=3,
    filter={"team": "Mumbai Indians"},
)
```

### 7️⃣ Update (**U**pdate)

```python
updated = Document(
    page_content="Virat Kohli, former RCB captain, is one of the greatest run-scorers in IPL.",
    metadata={"team": "Royal Challengers Bangalore"},
)
vector_store.update_document(document_id=ids[0], document=updated)
```

### 8️⃣ Delete (**D**elete)

```python
vector_store.delete(ids=[ids[1]])
```

### 9️⃣ Use as a retriever (RAG-ready)

```python
retriever = vector_store.as_retriever(search_kwargs={"k": 3})
retriever.invoke("Tell me about captaincy")
```

```mermaid
flowchart LR
    C["➕ add_documents"] --> R["👀 get / similarity_search"] --> U["✏️ update_document"] --> D["🗑️ delete"]
```

---

## 7. ⚠️ Common Pitfalls

| Pitfall | Fix |
|---|---|
| Used different embedding models for ingestion and querying | Always use the **same** embedding model for both |
| Data vanishes after restart | Set `persist_directory` |
| Read the score as "higher = better" | With Chroma's default distance, **lower score = more similar** |
| `collection_name` error | Names need **3–512 characters** (letters, digits, `.`, `_`, `-`) |
| Re-running `add_documents` creates duplicates | Pass your own `ids=[...]` or reset the collection |
| Empty query with a filter | Use a real query string |

## 8. 🧾 Cheat Sheet

| I want to… | Use |
|---|---|
| Build from documents / texts | `Chroma.from_documents(...)` / `Chroma.from_texts(...)` |
| Add more data | `add_documents(...)` / `add_texts(...)` |
| Top-k similar | `similarity_search(query, k=3)` |
| Top-k with scores | `similarity_search_with_score(query, k=3)` |
| Filter by metadata | `filter={"key": "value"}` |
| Plug into a chain / RAG | `as_retriever()` |
| Persist to disk | `persist_directory="path"` |

## 9. 🗂️ Setup & Project Structure

```
vector-stores-langchain/
├── README.md
├── assets/
│   └── vector-similarity.svg
├── .env                  # OPENAI_API_KEY=your_key_here
├── requirements.txt
└── vector_store_demo.py
```

```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python vector_store_demo.py
```

---

## ✅ Key Takeaways

- Keyword search matches **text**; vector search matches **meaning**.
- Embeddings (e.g. **512-dim**) + a **similarity measure** make "similar" computable.
- A vector store gives you **storage, similarity search, indexing and CRUD**.
- **Vector store** = lightweight, for prototypes. **Vector database** = production features (scaling, security, ACID-like).
- LangChain's **common interface** lets you swap backends with minimal code changes.
- **Chroma** hierarchy: **Tenant → Database → Collection → Doc**.

## 📚 References

- [LangChain Vector Stores](https://python.langchain.com/docs/integrations/vectorstores/)
- [Chroma Docs](https://docs.trychroma.com/)
- *Vector Stores in LangChain | Generative AI using LangChain | Video 12 | CampusX*