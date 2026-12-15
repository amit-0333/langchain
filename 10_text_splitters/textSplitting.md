# Text Splitting

> *Notes from my OneNote page, 01 April 2025.*

**Text Splitting** is the process of breaking large chunks of text (like articles, PDFs, HTML pages, or books) into smaller, manageable pieces (**chunks**) that an LLM can handle effectively.

---

## Table of Contents

1. [The Big Picture](#the-big-picture)
2. [Why Split Text?](#why-split-text)
3. [Types of Text Splitting](#types-of-text-splitting)
   - [1. Length-Based](#1-length-based)
   - [2. Text-Structure Based](#2-text-structure-based)
   - [3. Document-Structure Based](#3-document-structure-based)
   - [4. Semantic Meaning Based](#4-semantic-meaning-based)
4. [Chunk Size and Overlap](#chunk-size-and-overlap)
5. [Comparison](#comparison)
6. [Where Splitting Fits in a RAG Pipeline](#where-splitting-fits-in-a-rag-pipeline)
7. [Quick Start](#quick-start)

---

## The Big Picture

One large text goes in, several small chunks come out.

```mermaid
flowchart LR
    A["📄 Large Text<br/>(article, PDF, HTML, book)"] --> S{{"Text Splitter"}}
    S --> C1["🟨 Chunk 1"]
    S --> C2["🟨 Chunk 2"]
    S --> C3["🟨 Chunk 3"]

    style A fill:#b7e4c7,stroke:#2d6a4f,color:#000
    style C1 fill:#ffe599,stroke:#bf9000,color:#000
    style C2 fill:#ffe599,stroke:#bf9000,color:#000
    style C3 fill:#ffe599,stroke:#bf9000,color:#000
    style S fill:#e9ecef,stroke:#495057,color:#000
```

Plain-text version (renders anywhere):

```
                                    ┌──────────────┐
                               ┌──▶ │   Chunk 1    │
┌──────────────┐               │    └──────────────┘
│  ──────────  │               │    ┌──────────────┐
│  ──────────  │   Splitter    ├──▶ │   Chunk 2    │
│  ──────────  │ ─────────────▶│    └──────────────┘
│  ──────────  │               │    ┌──────────────┐
│  ──────────  │               └──▶ │   Chunk 3    │
└──────────────┘                    └──────────────┘
   Large Text                           Chunks
```

---

## Why Split Text?

### Overcoming model limitations
Many embedding models and language models have **maximum input size constraints**. Splitting allows us to process documents that would otherwise be too long to fit.

### Other common benefits
> These go beyond the part of my notes I captured; they are the standard reasons splitting is used.

- **Better retrieval:** small, focused chunks match a query more precisely than a whole book does.
- **Lower cost and latency:** only the relevant chunks are sent to the LLM.
- **Better answers:** less irrelevant context means less noise for the model.

---

## Types of Text Splitting

```mermaid
flowchart TD
    T["Text Splitting"] --> L["1. Length-Based"]
    T --> S["2. Text-Structure Based"]
    T --> D["3. Document-Structure Based"]
    T --> M["4. Semantic Meaning Based"]

    L --> L1["Split by characters or tokens"]
    S --> S1["Split by paragraphs → sentences → words"]
    D --> D1["Split by headings, HTML tags, code blocks"]
    M --> M1["Split where the meaning changes"]
```

### 1. Length-Based
Split the text into chunks of a fixed size, measured in **characters** or **tokens**.

- ✅ Simple, fast, predictable chunk sizes
- ❌ Can cut a sentence or idea in half

**How it works:** cut every N characters or tokens, with no regard for meaning.

```mermaid
flowchart LR
    A["📄 Large Text"] --> B{{"Cut every N<br/>chars / tokens"}}
    B --> C1["Chunk 1<br/>0 – N"]
    B --> C2["Chunk 2<br/>N – 2N"]
    B --> C3["Chunk 3<br/>2N – 3N"]

    style A fill:#b7e4c7,stroke:#2d6a4f,color:#000
    style C1 fill:#ffe599,stroke:#bf9000,color:#000
    style C2 fill:#ffe599,stroke:#bf9000,color:#000
    style C3 fill:#ffe599,stroke:#bf9000,color:#000
```

The weakness: cuts can land mid-sentence.

```
Original : The cat sat on the mat and looked out of the window at the birds.
Chunk 1  : The cat sat on the mat and looked out of the wi
Chunk 2  : ndow at the birds.
                    ↑ the word "window" was cut in half
```

```python
from langchain_text_splitters import CharacterTextSplitter

splitter = CharacterTextSplitter(
    separator="",
    chunk_size=500,
    chunk_overlap=50,
)
chunks = splitter.split_text(text)
```

### 2. Text-Structure Based
Use the natural structure of text (paragraphs, sentences, words) and split on the largest separator first, falling back to smaller ones only when needed.

- ✅ Keeps paragraphs and sentences together where possible
- ✅ A good default for most plain text

**How it works:** try the largest separator first. Only if a piece is still too big, fall back to the next smaller separator.

```mermaid
flowchart TD
    A["📄 Large Text"] --> B{"Split by paragraph"}
    B -->|piece fits| OK["✅ Keep as chunk"]
    B -->|too big| C{"Split by line"}
    C -->|piece fits| OK
    C -->|too big| D{"Split by sentence"}
    D -->|piece fits| OK
    D -->|too big| E{"Split by word"}
    E -->|piece fits| OK
    E -->|too big| F["Split by character"]
    F --> OK

    style A fill:#b7e4c7,stroke:#2d6a4f,color:#000
    style OK fill:#ffe599,stroke:#bf9000,color:#000
```

Separator priority: `paragraph` → `line` → `sentence` → `word` → `character`.

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", ". ", " ", ""],  # paragraph → line → sentence → word → char
)
chunks = splitter.split_text(text)
```

### 3. Document-Structure Based
Use the structure built into the document format, such as Markdown headers, HTML tags, JSON, or code syntax.

- ✅ Chunks follow the author's own sections
- ✅ Headers can be kept as metadata
- ❌ Only works when the document has clear structure

**How it works:** read the document's own headings or tags and cut at section boundaries. The headers are kept as metadata on each chunk.

```mermaid
flowchart TD
    DOC["📄 Markdown / HTML document"] --> H1["# Introduction"]
    DOC --> H2["# Methods"]
    DOC --> H3["# Results"]
    H2 --> H2a["## Data"]
    H2 --> H2b["## Model"]

    H1 --> C1["🟨 Chunk 1<br/>h1 = Introduction"]
    H2a --> C2["🟨 Chunk 2<br/>h1 = Methods<br/>h2 = Data"]
    H2b --> C3["🟨 Chunk 3<br/>h1 = Methods<br/>h2 = Model"]
    H3 --> C4["🟨 Chunk 4<br/>h1 = Results"]

    style DOC fill:#b7e4c7,stroke:#2d6a4f,color:#000
    style C1 fill:#ffe599,stroke:#bf9000,color:#000
    style C2 fill:#ffe599,stroke:#bf9000,color:#000
    style C3 fill:#ffe599,stroke:#bf9000,color:#000
    style C4 fill:#ffe599,stroke:#bf9000,color:#000
```

The same idea works for HTML tags (`<h1>`, `<h2>`), JSON keys, and code (functions and classes).

```python
from langchain_text_splitters import MarkdownHeaderTextSplitter

splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")]
)
docs = splitter.split_text(markdown_text)
```

### 4. Semantic Meaning Based
Split where the **meaning** changes. The text is embedded sentence by sentence, and a new chunk starts when the similarity between neighbouring sentences drops.

- ✅ Chunks are topically coherent
- ❌ Slower and costlier, since it needs embeddings at split time

**How it works:** embed each sentence, measure how similar neighbouring sentences are, and cut where the similarity drops sharply.

```mermaid
flowchart LR
    subgraph K1["🟨 Chunk 1: Pets"]
        S1["S1: Cats sleep a lot"] -- "sim 0.91" --> S2["S2: Kittens play"] -- "sim 0.88" --> S3["S3: Pets need care"]
    end
    subgraph K2["🟨 Chunk 2: Finance"]
        S4["S4: Stocks fell today"] -- "sim 0.90" --> S5["S5: Markets are volatile"]
    end
    S3 -. "sim 0.21 ✂ split here" .-> S4
```

The overall pipeline:

```mermaid
flowchart LR
    A["Split into<br/>sentences"] --> B["Embed each<br/>sentence"]
    B --> C["Compare neighbours<br/>(cosine similarity)"]
    C --> D{"Similarity below<br/>threshold?"}
    D -->|yes| E["✂ Start a new chunk"]
    D -->|no| F["Keep in same chunk"]
```

```python
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings

splitter = SemanticChunker(OpenAIEmbeddings())
docs = splitter.create_documents([text])
```

---

## Chunk Size and Overlap

Two settings matter most:

| Setting | What it does | Too small | Too large |
|---|---|---|---|
| `chunk_size` | Maximum size of each chunk | Loses context | Dilutes meaning, may exceed model limits |
| `chunk_overlap` | Text repeated between neighbouring chunks | Ideas get cut at the boundary | Wasted storage and duplicate results |

```
Chunk 1: [ ................ overlap ]
Chunk 2:                [ overlap ................ overlap ]
Chunk 3:                                   [ overlap ................ ]
```

A common starting point is a chunk size of **300-1000 tokens** with an overlap of **10-20%**, then tune based on retrieval quality.

---

## Comparison

| Strategy | Respects meaning | Respects structure | Speed | Best for |
|---|:---:|:---:|:---:|---|
| Length-Based | ❌ | ❌ | ⚡⚡⚡ | Quick baselines, uniform data |
| Text-Structure | ⚠️ partly | ✅ | ⚡⚡ | General prose, a safe default |
| Document-Structure | ⚠️ partly | ✅✅ | ⚡⚡ | Markdown, HTML, code, reports |
| Semantic Meaning | ✅✅ | ❌ | ⚡ | Long, mixed-topic documents |

---

## Where Splitting Fits in a RAG Pipeline

```mermaid
flowchart LR
    A["Load documents<br/>(PDF, HTML, ...)"] --> B["Split into chunks"]
    B --> C["Embed each chunk"]
    C --> D[("Vector store")]
    Q["User question"] --> E["Embed question"]
    E --> D
    D --> F["Top-k relevant chunks"]
    F --> G["LLM generates answer"]
    Q --> G

    style B fill:#ffe599,stroke:#bf9000,color:#000
```

Splitting (the highlighted step) happens once, before embedding. Its quality directly affects what the retriever can find later.

---

## Quick Start

```bash
pip install langchain-text-splitters
```

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

text = open("my_document.txt").read()

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_text(text)

print(f"{len(chunks)} chunks created")
print(chunks[0])
```

---

## Summary

- Text splitting turns **one large text into many small chunks** an LLM can handle.
- It is needed because models have **maximum input size limits**.
- Four approaches: **length-based, text-structure, document-structure, semantic meaning**.
- Tune `chunk_size` and `chunk_overlap` to your data, and check retrieval quality.