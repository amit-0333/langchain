# LangChain Study Notes

Notes organized by the video's chapters:

1. [Intro](#1-intro)
2. [What is LangChain?](#2-what-is-langchain)
3. [Why do we need LangChain?](#3-why-do-we-need-langchain)
4. [High-level discussion of an app](#4-high-level-discussion-of-an-app)
5. [Benefits of LangChain](#5-benefits-of-langchain)
6. [What can you build with LangChain?](#6-what-can-you-build-with-langchain)
7. [Alternatives to LangChain](#7-alternatives-to-langchain)

> Version note: LangChain changes quickly. Examples below follow the modern (v1.x) style with `langchain-core`, provider packages like `langchain-openai`, and LCEL. If something fails, check the official docs for your installed version.

---

## 1. Intro

Big picture: LLMs (GPT, Claude, Gemini, Llama...) are powerful, but a raw model call is not an application. Real apps need your own data, memory, tools, structured outputs and multi-step logic. **LangChain is the framework that connects all of that.**

Setup used in all examples:

```bash
pip install langchain langchain-openai langchain-community langchain-text-splitters faiss-cpu pypdf
export OPENAI_API_KEY="sk-..."   # or use any other provider
```

---

## 2. What is LangChain?

**LangChain is an open-source framework for building applications powered by LLMs.** It gives you standard building blocks and lets you chain them together.

Core building blocks:

| Component | What it does | Example |
|-----------|--------------|---------|
| **Models** | Unified interface to LLMs / chat models / embedding models | `ChatOpenAI`, `ChatAnthropic` |
| **Prompts** | Reusable templates with variables | `ChatPromptTemplate` |
| **Output parsers** | Turn LLM text into strings/JSON/objects | `StrOutputParser`, structured output |
| **Document loaders** | Load PDFs, web pages, CSVs, Notion, etc. | `PyPDFLoader`, `WebBaseLoader` |
| **Text splitters** | Break large docs into chunks | `RecursiveCharacterTextSplitter` |
| **Embeddings** | Convert text to vectors | `OpenAIEmbeddings` |
| **Vector stores** | Store/search vectors by similarity | FAISS, Chroma, Pinecone |
| **Retrievers** | Fetch relevant chunks for a query | `vectorstore.as_retriever()` |
| **Memory / state** | Keep conversation context | chat history, LangGraph checkpointers |
| **Tools** | Functions the LLM can call | search, calculator, APIs, DB |
| **Agents** | LLM decides which tools to call and in what order | `create_agent` |
| **Chains (LCEL)** | Pipe components together with `\|` | `prompt \| model \| parser` |

Minimal example:

```python
from langchain.chat_models import init_chat_model

llm = init_chat_model("gpt-4o-mini", model_provider="openai")
print(llm.invoke("Explain LangChain in one sentence.").content)
```

Related ecosystem pieces:
- **langchain-core**: base abstractions and LCEL
- **Provider packages**: `langchain-openai`, `langchain-anthropic`, etc.
- **LangGraph**: stateful, controllable agent/workflow orchestration
- **LangSmith**: tracing, debugging, evaluation, monitoring

---

## 3. Why do we need LangChain?

### Problems with using an LLM alone

1. **Knowledge cutoff**: it doesn't know recent events.
2. **No access to your private data** (PDFs, databases, company docs).
3. **Limited context window**: you can't paste a 500-page document.
4. **Stateless**: every call forgets the previous one unless you resend history.
5. **Can't take actions**: it can't query an API or run code by itself.
6. **Messy text output**: apps need predictable JSON or objects.
7. **Provider lock-in**: every vendor has a different SDK.

### How LangChain solves them

| Problem | LangChain answer |
|---------|------------------|
| Private data | Loaders + embeddings + vector store + retriever (RAG) |
| Context limit | Split docs, retrieve only relevant chunks |
| No memory | Message history / LangGraph state |
| No actions | Tools + agents |
| Messy output | Output parsers / `with_structured_output` |
| Vendor lock-in | One interface, swap the model by changing one line |

### Without vs. with LangChain

```python
# Without: tied to one vendor's SDK, manual prompt strings, manual parsing
from openai import OpenAI
client = OpenAI()
resp = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": f"Translate to French: {text}"}],
)
answer = resp.choices[0].message.content
```

```python
# With LangChain: reusable, composable, provider-agnostic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model

llm = init_chat_model("gpt-4o-mini", model_provider="openai")
prompt = ChatPromptTemplate.from_template("Translate to {language}: {text}")

chain = prompt | llm | StrOutputParser()
print(chain.invoke({"language": "French", "text": "Good morning"}))
```

To switch to Claude, only the model line changes:

```python
llm = init_chat_model("claude-sonnet-4-5", model_provider="anthropic")
```

---

## 4. High-level discussion of an app

This is the longest part of the video. The typical example is a **document Q&A app (RAG: Retrieval-Augmented Generation)**, e.g. "chat with your PDF".

### Architecture

```
                 ┌────────────── INDEXING (done once) ──────────────┐
  Documents ──► Loader ──► Text Splitter ──► Embeddings ──► Vector Store
   (PDF/Web)               (chunks)          (vectors)       (FAISS/Chroma)

                 ┌────────────── QUERYING (every question) ─────────┐
  User question ──► Embed question ──► Retriever (top-k similar chunks)
                                              │
                                              ▼
                      Prompt = instructions + retrieved context + question
                                              │
                                              ▼
                                            LLM ──► Answer
```

### Step-by-step with code

**Step 1: Load documents**

```python
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("my_notes.pdf")
docs = loader.load()          # list of Document(page_content, metadata)
print(len(docs), docs[0].metadata)
```

**Step 2: Split into chunks**

Why: LLMs have limited context, and smaller chunks give more precise retrieval.

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,      # characters per chunk
    chunk_overlap=200,    # overlap so ideas aren't cut in half
)
chunks = splitter.split_documents(docs)
```

**Step 3: Embed and store in a vector database**

Embeddings turn text into numbers so that similar meanings are close together.

```python
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = FAISS.from_documents(chunks, embeddings)
vectorstore.save_local("faiss_index")     # persist to disk
```

**Step 4: Create a retriever**

```python
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
retriever.invoke("What is the refund policy?")   # returns the 4 most relevant chunks
```

**Step 5: Build the chain (prompt + LLM)**

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain.chat_models import init_chat_model

llm = init_chat_model("gpt-4o-mini", model_provider="openai", temperature=0)

prompt = ChatPromptTemplate.from_template("""
Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question: {question}
""")

def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
```

**Step 6: Ask questions**

```python
print(rag_chain.invoke("What is the refund policy?"))

# Streaming tokens as they are generated
for token in rag_chain.stream("Summarize chapter 2"):
    print(token, end="", flush=True)
```

### Key concepts to remember

- **Runnable**: anything with `.invoke()`, `.stream()`, `.batch()` (and async versions).
- **LCEL (LangChain Expression Language)**: the `|` operator that pipes the output of one runnable into the next.
- **Chunk size / overlap**: the most important tuning knobs for RAG quality.
- **k (top-k)**: how many chunks to retrieve. Too low misses info, too high adds noise.
- **Grounding prompt**: "answer only from the context" reduces hallucination.

### Adding conversation memory

```python
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder("history"),
    ("human", "{input}"),
])

store = {}
def get_history(session_id):
    return store.setdefault(session_id, InMemoryChatMessageHistory())

chat = RunnableWithMessageHistory(
    prompt | llm,
    get_history,
    input_messages_key="input",
    history_messages_key="history",
)

cfg = {"configurable": {"session_id": "user1"}}
chat.invoke({"input": "My name is Riya."}, config=cfg)
print(chat.invoke({"input": "What's my name?"}, config=cfg).content)   # Riya
```

> For new, more complex apps, the recommended route is **LangGraph** state and checkpointers for memory.

---

## 5. Benefits of LangChain

1. **Modularity**: every piece (model, retriever, parser) is swappable.
2. **Model/provider agnostic**: switch OpenAI, Anthropic, Google or local models (Ollama) with one line.
3. **Huge integration library**: hundreds of loaders, vector stores, tools and APIs out of the box.
4. **Composability (LCEL)**: build pipelines with `|`.
5. **Built-in streaming, async and batching** for every runnable.
6. **Faster prototyping**: a working RAG app in about 30 lines.
7. **Structured output**: get typed objects, not just text.
8. **Observability**: LangSmith traces every step, token and latency.
9. **Active community and docs**: lots of examples and templates.

Example of swapping providers and getting structured output:

```python
from pydantic import BaseModel

class Movie(BaseModel):
    title: str
    year: int
    genre: str

structured_llm = llm.with_structured_output(Movie)
result = structured_llm.invoke("Tell me about the movie Inception")
print(result.title, result.year)       # Inception 2010
```

Batching and async:

```python
chain.batch([{"language": "French", "text": "Hello"},
             {"language": "Spanish", "text": "Hello"}])
# await chain.ainvoke({...})   # async version
```

---

## 6. What can you build with LangChain?

| Use case | How it works | Key components |
|----------|--------------|----------------|
| **Chat with your documents** (RAG) | Retrieve chunks, then answer | Loader, splitter, vector store, retriever |
| **Chatbots with memory** | Keeps conversation context | Message history, LangGraph |
| **AI agents** | LLM picks tools to reach a goal | Tools, `create_agent`, LangGraph |
| **Summarizers** | Summarize long docs/videos | Splitter + map-reduce summarization |
| **SQL / data assistants** | Natural language to SQL queries | SQL toolkit, tools |
| **Data extraction** | Pull structured fields from text, invoices, resumes | `with_structured_output` |
| **Code assistants** | Explain, review, generate code | Prompts + tools |
| **Customer support bots** | Answer from the knowledge base and escalate | RAG + tools |
| **Research assistants** | Search the web, read, synthesize | Search tool + agent |
| **Multi-agent systems** | Several specialized agents collaborate | LangGraph |
| **Enterprise knowledge assistants** | Q&A over internal company data | RAG + permissions + connectors |

### Example: an agent with tools

```python
from langchain.agents import create_agent
from langchain_core.tools import tool

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"It's 31°C and humid in {city}."      # replace with a real API call

@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b

agent = create_agent(
    model="openai:gpt-4o-mini",
    tools=[get_weather, multiply],
    system_prompt="You are a helpful assistant. Use tools when needed.",
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "What's the weather in Kolkata, and what is 12.5 x 8?"}]}
)
print(result["messages"][-1].content)
```

The agent loop: **Think, then call a tool, then observe the result, then think again, and repeat until it can give the final answer.**

### Example: summarizing a long document

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Map: summarize each chunk
summ_prompt = ChatPromptTemplate.from_template("Summarize this in 3 bullets:\n\n{text}")
summ_chain = summ_prompt | llm | StrOutputParser()
partials = summ_chain.batch([{"text": c.page_content} for c in chunks])

# Reduce: combine the summaries
final_prompt = ChatPromptTemplate.from_template("Combine these into one concise summary:\n\n{text}")
print((final_prompt | llm | StrOutputParser()).invoke({"text": "\n".join(partials)}))
```

---

## 7. Alternatives to LangChain

The video's last chapter shows a screenshot of an alternative that markets itself as "Build AI Knowledge Assistants over your enterprise data". That looks like **LlamaIndex**, which is data/RAG-focused.

| Framework | Best for | Notes |
|-----------|----------|-------|
| **LlamaIndex** | RAG and data ingestion/indexing over documents | Strong data connectors, more focused on retrieval |
| **LangGraph** | Complex stateful agents and workflows | From the LangChain team, often used alongside it |
| **Haystack** (deepset) | Production search/RAG pipelines | Pipeline-based, enterprise focus |
| **Semantic Kernel** (Microsoft) | .NET / C# / Java / Python enterprise apps | Plugin and planner model |
| **CrewAI** | Multi-agent role-playing teams | Easy "crew of agents" abstraction |
| **AutoGen** (Microsoft) | Conversational multi-agent systems | Agent-to-agent chat |
| **DSPy** | Programmatic prompt optimization | Treats prompts as optimizable code |
| **Vendor SDKs directly** (OpenAI, Anthropic) | Simple apps, full control | No framework overhead |
| **No framework** | Tiny apps | Often enough: an API call plus a vector DB |

### LangChain vs. alternatives, quick decision guide

- Need **many integrations + flexible chains/agents** → LangChain (+ LangGraph)
- Need **deep document indexing and retrieval** → LlamaIndex
- Need **multiple collaborating agents** → LangGraph, CrewAI or AutoGen
- Building a **very simple app** → just use the provider SDK

### Honest downsides of LangChain (so you can judge)

- Many abstractions, which can feel heavy for simple tasks
- The API has changed a lot between versions, so old tutorials may break
- Debugging deep chains can be hard without LangSmith

---

## Quick cheat sheet

```python
# Model
llm = init_chat_model("gpt-4o-mini", model_provider="openai")

# Chain
chain = prompt | llm | StrOutputParser()
chain.invoke({...})  ·  chain.stream({...})  ·  chain.batch([...])

# RAG
docs = Loader(...).load()
chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
vs = FAISS.from_documents(chunks, OpenAIEmbeddings())
retriever = vs.as_retriever(search_kwargs={"k": 4})

# Structured output
llm.with_structured_output(MyPydanticModel)

# Agent
agent = create_agent(model="openai:gpt-4o-mini", tools=[...])
```

## Suggested learning path

1. Call a chat model and use prompt templates
2. Chain with `|` and parse output
3. Build the PDF Q&A (RAG) app from Section 4
4. Add memory
5. Add tools and build an agent
6. Learn LangGraph for complex workflows
7. Trace and evaluate with LangSmith

## Resources

- Docs: https://python.langchain.com
- LangGraph: https://langchain-ai.github.io/langgraph/
- LangSmith: https://smith.langchain.com