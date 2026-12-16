# YouTube Chat using RAG (LangChain)

My learning notes on RAG, with a small project: ask questions about a YouTube video.

## What is RAG?

**RAG = Retrieval-Augmented Generation.**

An LLM does not know what is inside my video. So we first **find** the related text, **add** it to the prompt, and then the LLM **answers** using it.

| Step | Meaning |
|---|---|
| Indexing | Load the text, split it, turn it into vectors, store them |
| Retrieval | Find the chunks related to the question |
| Augmentation | Put those chunks and the question in a prompt |
| Generation | The LLM writes the answer |

## 🗺️ Full RAG Pipeline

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

In this project, the source is a **YouTube transcript**.

## Tools Used

| Part | Tool |
|---|---|
| Transcript | `youtube-transcript-api` |
| Text splitter | `RecursiveCharacterTextSplitter` |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` (Hugging Face) |
| Vector store | FAISS |
| LLM | `nvidia/nemotron-3.5-super-vl-120b-a12b` (NVIDIA) |
| Framework | LangChain |

## Setup

This notebook runs on Google Colab.

```bash
pip install -qU langchain-nvidia-ai-endpoints langchain-huggingface sentence-transformers langchain-text-splitters
pip install -q youtube-transcript-api langchain-community langchain-openai faiss-cpu tiktoken python-dotenv
```

Add your `NVIDIA_API_KEY` in **Colab Secrets**.

## Step by Step

### 1a. Load the transcript

Use only the video ID, not the full URL.

```python
video_id = "Gfr50f6ZBvo"
transcript_list = YouTubeTranscriptApi().fetch(video_id, languages=["en"])
transcript = " ".join(chunk.text for chunk in transcript_list)
```

### 1b. Split the text

```python
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.create_documents([transcript])
```

- `chunk_size`: maximum characters in one chunk
- `chunk_overlap`: characters that can repeat between chunks, so meaning is not cut off

This video gave **168 chunks**.

### 1c and 1d. Embed and store

```python
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_store = FAISS.from_documents(chunks, embedding_model)
```

An **embedding** is a list of numbers that shows the meaning of a text.

### 2. Retrieval

```python
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
```

`k=4` means: give the 4 most similar chunks.

### 3. Augmentation

```python
prompt = PromptTemplate(
    template="""
      You are a helpful assistant.
      Answer ONLY from the provided transcript context.
      If the context is insufficient, just say you don't know.

      {context}
      Question: {question}
    """,
    input_variables=['context', 'question']
)
```

### 4. Generation

```python
model = ChatNVIDIA(
    model="nvidia/nemotron-3.5-super-vl-120b-a12b",
    temperature=0.5,
    max_completion_tokens=2048,
)
```

## Building the Chain

A chain joins all the steps, so one `invoke` does everything.

```python
def format_docs(retrieved_docs):
    return "\n\n".join(doc.page_content for doc in retrieved_docs)

parallel_chain = RunnableParallel({
    'context': retriever | RunnableLambda(format_docs),
    'question': RunnablePassthrough()
})

main_chain = parallel_chain | prompt | model | StrOutputParser()

main_chain.invoke("Is nuclear fusion discussed in this video?")
```

| Part | What it does |
|---|---|
| `RunnableParallel` | Runs two paths with the same input |
| `RunnableLambda` | Uses my own function inside a chain |
| `RunnablePassthrough` | Passes the question as it is |
| `StrOutputParser` | Gives the answer as plain text |