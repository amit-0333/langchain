# 📚 RAG: Retrieval Augmented Generation

## 🔁 Recap

```mermaid
flowchart TD
    RAG --> A[📄 Document Loader]
    RAG --> B[✂️ Text Splitter]
    RAG --> C[🗄️ Vector Store]
    RAG --> D[🔍 Retrievers]
```

---

## ❓ 1. The Problem

A normal LLM answers only from its **parametric knowledge** (what is stored in its weights during training).

```mermaid
flowchart LR
    Q([Query / Prompt]) --> L[🧠 LLM] --> R([Response])
    K[(Parametric knowledge)] -.-> L
```

| Problem | Example |
|---|---|
| 🔒 **Private data** | "How many leaves does *my* company give?" |
| 🕒 **Recent data** | "What happened yesterday?" |
| 🌀 **Hallucination** | Confidently inventing a fact, date or source |

---

## 🛠️ 2. Solution A: Fine-tuning

Take a **pretrained LLM** and train it further on your domain data.

> 🎓 **Analogy:** a student is the LLM, engineering college is **pretraining**, and company training is **fine-tuning**.

| Step | What happens |
|---|---|
| 1. Collect data | A few hundred to a few hundred thousand curated examples (prompt → desired output) |
| 2. Choose a method | Full fine-tuning, LoRA / QLoRA, or adapters |
| 3. Train a few epochs | Update a small part (LoRA) or all weights (full) |
| 4. Evaluate and safety-test | Check accuracy, factuality, hallucination rate, red-team |

### Types of fine-tuning

```mermaid
flowchart TD
    F[Fine-tuning] --> S[Supervised]
    F --> C[Continued pretraining]
    F --> H[RLHF]
```

| Type | Training data | Example |
|---|---|---|
| **Supervised** | Labelled pairs: prompt → answer | "Summarise this ticket" → ideal summary |
| **Continued pretraining** | Unlabelled domain text | Thousands of medical papers |
| **RLHF** (Reinforcement Learning from Human Feedback) | Humans rank responses | Answer A is better than answer B |

```mermaid
flowchart LR
    A[Model writes answers] --> B[Humans rank them] --> C[Reward model learns preferences] --> D[Model is optimised for reward] --> A
```

### ⚠️ Limits of fine-tuning
- Costs compute and needs ML skill
- New data means training again
- Reduces but does not remove hallucination

---

## 💡 3. Solution B: In-Context Learning

The model learns a task **from the prompt itself**. The weights do **not** change.

### Few-shot learning
Give a few solved examples, then the real question.

```text
Text: "I love this phone"        → Positive
Text: "Battery died in an hour"  → Negative
Text: "Camera is amazing"        → ?
```

| Style | Examples given |
|---|---|
| Zero-shot | 0 |
| One-shot | 1 |
| Few-shot | A few |

### 🌱 Emergent property
An ability that appears in large models without being directly trained for, and is weak or absent in small ones. In-context learning is the usual example, seen clearly with GPT-3. Researchers still debate how "sudden" emergence really is.

---

## 🚀 4. From In-Context Learning to RAG

Instead of giving only **example tasks**, give the model **facts, documents and manuals** as context.

```text
You are a helpful assistant.
Answer the question ONLY from the provided context.
If the context is insufficient, just say you don't know.

{context}
Question: {question}
```

**RAG = the LLM answers using information retrieved at query time and added to its prompt.**

```mermaid
flowchart LR
    Q([Query]) --> P[Prompt]
    C{{Context}} --> P
    P --> L[🧠 LLM] --> R([Response])
```

---

## ⚙️ 5. How RAG Works

```mermaid
flowchart LR
    A[1. Indexing] --> B[2. Retrieval] --> C[3. Augmentation] --> D[4. Generation]
```

### 5.1 🗂️ Indexing
**Preparing your knowledge base so it can be searched efficiently at query time.** It has 4 sub-steps.

```mermaid
flowchart TD
    W[🌐 Source] -->|Document Loader| D[📄 Document]
    D -->|Text Splitter| C1[Chunk 1] & C2[Chunk 2] & C3[Chunk 3]
    C1 & C2 & C3 --> E[🔷 Embedding Model]
    E --> V[(🗄️ Vector Store)]
```

#### ① Document ingestion
Load your source knowledge into memory.

| Source | Loader |
|---|---|
| PDF | `PyPDFLoader` |
| YouTube transcript | `YoutubeLoader` |
| Web page | `WebBaseLoader` |
| Git repo | `GitLoader` |

#### ② Text chunking
Break large documents into small, meaningful chunks.

- LLMs have **context limits**
- Smaller, focused chunks give **better semantic search**

Tools: `RecursiveCharacterTextSplitter`, `MarkdownHeaderTextSplitter`, `SemanticChunker`

#### ③ Embedding generation
Convert each chunk into a vector, so similar meanings sit close together.

`"I love dogs"` → `[0.12, -0.45, 0.88, ...]`

Tools: `OpenAIEmbeddings`, `HuggingFaceEmbeddings` (sentence-transformers)

#### ④ Storage in a vector store
Store **vectors + original chunk text + metadata**.

Options: FAISS, Chroma, Pinecone, Weaviate, Qdrant

### 5.2 🔍 Retrieval
Find the chunks most relevant to the question. Runs for **every query**.

```mermaid
flowchart BT
    Q((Query)) --> R[Retriever]
    R -->|Semantic Search| VS[(Vector Store)]
    VS --> CTX[[Most relevant chunks = Context]]
```

1. **Embed the query** with the same model used in indexing
2. **Search** the store (similarity or MMR)
3. **Rank** the matches, optionally with a reranker
4. **Fetch** the text of the top `k` chunks

Strategies: similarity, MMR, Multi-Query, Contextual Compression.

### 5.3 🧩 Augmentation
Build the prompt.

```mermaid
flowchart LR
    Q((Query)) --> R[Retriever]
    R -->|Semantic Search| VS[(Vector Store)]
    VS --> CQ["Most relevant chunks (Context) + Query"]
    Q --> CQ
    CQ --> P[Prompt]
```

For the question "How many sick leaves do I get?", the final prompt is:

```text
Answer ONLY from the context. If it is insufficient, say you don't know.

Sick leave is 10 days per year.

Question: How many sick leaves do I get?
```

### 5.4 ✍️ Generation
Produce the answer.

```mermaid
flowchart LR
    Q((Query)) --> R[Retriever]
    R -->|Semantic Search| VS[(Vector Store)]
    VS --> CQ["Most relevant chunks (Context) + Query"]
    Q --> CQ
    CQ --> P[Prompt] --> L[LLM] --> A([Response])
```

1. The LLM **reads** the augmented prompt
2. It **writes** an answer from the context
3. The output is **parsed**, and sources can be attached

### 🗺️ Full RAG Pipeline

```mermaid
flowchart TD
    W[Web page / Source] -->|Document Loader| D[Document]
    D -->|Text Splitter| C1[Chunk 1] & C2[Chunk 2] & C3[Chunk 3] & C4[Chunk 4]
    C1 & C2 & C3 & C4 --> E[Embedding Model]
    E --> V1[Vector 1] & V2[Vector 2] & V3[Vector 3] & V4[Vector 4]
    V1 & V2 & V3 & V4 --> VS[(Vector Store)]

    Q((Query)) --> R[Retriever]
    R -->|Semantic Search| VS
    VS --> CQ["Most relevant chunks (Context) + Query"]
    Q --> CQ
    CQ --> P[Prompt] --> L[LLM] --> A([Response])
```

---

## 🆚 Without RAG vs With RAG

*Illustrative answers, not real model output.*

**Question:** "How many sick leaves does my company give?"

| Without RAG | With RAG |
|---|---|
| "Companies usually give 7 to 12 days." (a guess) | "You get 10 sick leaves per year." (from your policy) |

---

## 🩺 When RAG Fails

| Symptom | Likely cause | Fix |
|---|---|---|
| Answer is cut off or incomplete | Chunks too small | Increase `chunk_size` or `chunk_overlap` |
| Answer is vague | Chunks too large | Reduce `chunk_size` |
| Wrong chunks retrieved | Weak embeddings or unclear query | Try another model or Multi-Query |
| Repeated information | Similar chunks | Use MMR |
| Model ignores the context | Weak prompt | Say "answer ONLY from context", lower temperature |
| "I don't know" although the data exists | `k` too low | Increase `k` |

**Debug tip:** print the retrieved chunks first. If the answer isn't in them, the problem is retrieval, not the LLM.

```python
for d in retriever.invoke("How many sick leaves do I get?"):
    print(d.page_content)
```

---

## 🧪 6. Worked Example

**Question:** "How many sick leaves do I get?"

| Stage | What happens |
|---|---|
| Indexing (done earlier) | HR policy is chunked, embedded and stored |
| Retrieval | Finds "Sick leave is 10 days per year." |
| Augmentation | That line and the question go into the prompt |
| Generation | "You get 10 sick leaves per year." |

---

## 💻 7. Complete Code

Set `NVIDIA_API_KEY` first.

```bash
pip install langchain-community langchain-text-splitters langchain-nvidia-ai-endpoints langchain-huggingface sentence-transformers faiss-cpu
```

```python
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Indexing
text = """Employees get 18 paid leaves per year.
Sick leave is 10 days per year.
Employees can work from home 2 days a week.
Salary is credited on the last working day of each month."""

splitter = RecursiveCharacterTextSplitter(chunk_size=80, chunk_overlap=0)
chunks = splitter.create_documents([text])

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_store = FAISS.from_documents(chunks, embeddings)

# 2. Retrieval
retriever = vector_store.as_retriever(search_kwargs={"k": 2})

# 3. Augmentation
prompt = ChatPromptTemplate.from_template(
    "Answer ONLY from the context. If it is insufficient, say you don't know.\n\n"
    "{context}\n\nQuestion: {question}"
)

def join_docs(docs):
    return "\n".join(d.page_content for d in docs)

# 4. Generation
model = ChatNVIDIA(model="nvidia/nemotron-3.5-super-vl-120b-a12b", max_completion_tokens=2048)

chain = (
    {"context": retriever | join_docs, "question": RunnablePassthrough()}
    | prompt | model | StrOutputParser()
)

print(chain.invoke("How many sick leaves do I get?"))
```

---

## ⚖️ 8. RAG vs Fine-tuning

| Point | RAG | Fine-tuning |
|---|---|---|
| Changes model weights | No | Yes |
| New data | Update the index | Retrain |
| Best for | Facts, private and recent data | Style, format, domain behaviour |
| Cost | Usually lower | Usually higher |
| Shows sources | Can | Not normally |

---

## 📝 Quick Revision

- **LLM problems:** private data, recent data, hallucination
- **Fine-tuning:** changes weights (supervised, continued pretraining, RLHF)
- **In-context learning:** learns from the prompt, weights unchanged
- **RAG:** Indexing → Retrieval → Augmentation → Generation
- **Indexing:** Load → Chunk → Embed → Store