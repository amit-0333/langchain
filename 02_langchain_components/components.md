# LangChain Components: Study Notes

Covers the six core components of LangChain: **Models, Prompts, Chains, Indexes, Memory, Agents**.

1. [Intro](#1-intro)
2. [Recap](#2-recap)
3. [LangChain components overview](#3-langchain-components-overview)
4. [Models](#4-models)
5. [Prompts](#5-prompts)
6. [Chains](#6-chains)
7. [Indexes](#7-indexes)
8. [Memory](#8-memory)
9. [Agents](#9-agents)
10. [Cheat sheet](#cheat-sheet)

> Version note: LangChain has changed a lot. In v1.x, older classes such as `LLMChain`, `SequentialChain` and `ConversationBufferMemory` are legacy (moved to `langchain-classic`). These notes explain the original concepts and show the modern equivalent, so old tutorials still make sense.

Setup for all examples:

```bash
pip install langchain langchain-openai langchain-community langchain-text-splitters faiss-cpu pypdf
export OPENAI_API_KEY="sk-..."
```

---

## 1. Intro

This session goes one level deeper than "what is LangChain". Instead of building one app, it walks through each **building block** (component) that every LangChain app is made from. Learn these six and you can read or build almost any LangChain project.

---

## 2. Recap

From the previous video (see `README_langchain_intro.md`):

- LangChain is an open-source framework for building LLM-powered apps.
- It exists because raw LLMs lack private data access, memory, tools and a standard interface.
- The classic app is **RAG**: load, split, embed, store, retrieve, then answer.
- Benefits: modularity, provider independence, many integrations, and easy composition.

---

## 3. LangChain components overview

```
                    ┌─────────┐
                    │ Models  │  talk to the LLM
                    └────┬────┘
   ┌─────────┐      ┌────┴────┐      ┌─────────┐
   │ Prompts │──────│LangChain│──────│ Chains  │
   └─────────┘      └────┬────┘      └─────────┘
   ┌─────────┐           │           ┌─────────┐
   │ Indexes │───────────┤───────────│ Memory  │
   └─────────┘           │           └─────────┘
                    ┌────┴────┐
                    │ Agents  │
                    └─────────┘
```

| Component | One-line meaning | Question it answers |
|-----------|------------------|---------------------|
| **Models** | Interface to LLMs / embedding models | "Which AI do I talk to?" |
| **Prompts** | Templates that build the input | "What do I ask, and how?" |
| **Chains** | Pipelines connecting steps | "In what order do things run?" |
| **Indexes** | Connect your own data | "How does it know my documents?" |
| **Memory** | Remember past turns | "How does it remember the conversation?" |
| **Agents** | LLM decides actions and tools | "How does it act and decide by itself?" |

---

## 4. Models

The **Model** component is the standard interface to AI models, so you can swap providers without rewriting your app.

### 4.1 Types of models

| Type | Input → Output | Used for |
|------|----------------|----------|
| **LLM** (text completion) | string → string | Older style, plain text in/out |
| **Chat model** | list of messages → message | Modern default (GPT-4o, Claude, Gemini) |
| **Embedding model** | text → vector of numbers | Search, similarity, RAG |

### 4.2 Language / chat models

```python
from langchain.chat_models import init_chat_model

llm = init_chat_model("gpt-4o-mini", model_provider="openai", temperature=0.7)

response = llm.invoke("Write a one-line poem about Kolkata.")
print(response.content)
```

**Important parameters**

| Parameter | Effect |
|-----------|--------|
| `temperature` | 0 = focused and deterministic, 1+ = creative and random |
| `max_tokens` | Maximum length of the reply |
| `model` | Which model to use |
| `timeout`, `max_retries` | Reliability controls |

**Message types** (for chat models)

```python
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

messages = [
    SystemMessage(content="You are a helpful math tutor."),
    HumanMessage(content="What is 15% of 200?"),
]
print(llm.invoke(messages).content)
```

- `SystemMessage`: sets behavior and role
- `HumanMessage`: what the user says
- `AIMessage`: what the model replied (used for history)

### 4.3 Swapping providers (the main selling point)

```python
llm = init_chat_model("gpt-4o-mini", model_provider="openai")
llm = init_chat_model("claude-sonnet-4-5", model_provider="anthropic")
llm = init_chat_model("gemini-2.0-flash", model_provider="google_genai")
# Everything below this line stays exactly the same
```

**Open-source / local models** (free, private):

```python
from langchain_ollama import ChatOllama
llm = ChatOllama(model="llama3.2")
```

### 4.4 Embedding models

Convert text into vectors so that similar meanings are mathematically close.

```python
from langchain_openai import OpenAIEmbeddings

emb = OpenAIEmbeddings(model="text-embedding-3-small")

vec = emb.embed_query("Delhi is the capital of India")
print(len(vec))                         # e.g. 1536 numbers

vecs = emb.embed_documents(["cat", "kitten", "car"])   # list of vectors
```

Similarity example:

```python
import numpy as np

def cosine(a, b):
    a, b = np.array(a), np.array(b)
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))

cat, kitten, car = vecs
print(cosine(cat, kitten))   # high  (similar meaning)
print(cosine(cat, car))      # lower
```

### 4.5 Useful model features

```python
# Streaming
for chunk in llm.stream("Explain gravity simply"):
    print(chunk.content, end="", flush=True)

# Batch
llm.batch(["Hi", "Hello", "Namaste"])

# Structured output
from pydantic import BaseModel
class Person(BaseModel):
    name: str
    age: int

llm.with_structured_output(Person).invoke("Riya is 24 years old")
```

---

## 5. Prompts

The input to an LLM is a **prompt**. The prompt component makes prompts reusable, dynamic and consistent. The quality of the output depends heavily on the prompt.

### 5.1 Why not just use f-strings?

Templates give you validation (missing variables raise an error), reuse, message roles, composition with chains, and easy few-shot examples.

### 5.2 `PromptTemplate` (single string)

```python
from langchain_core.prompts import PromptTemplate

prompt = PromptTemplate.from_template(
    "Explain {topic} to a {audience} in {n} sentences."
)

filled = prompt.invoke({"topic": "blockchain", "audience": "10 year old", "n": 3})
print(filled.text)

# Run it
print(llm.invoke(filled).content)
```

### 5.3 `ChatPromptTemplate` (role-based messages)

```python
from langchain_core.prompts import ChatPromptTemplate

chat_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a {role}. Answer in a {tone} tone."),
    ("human", "{question}"),
])

messages = chat_prompt.invoke({
    "role": "senior Python developer",
    "tone": "friendly",
    "question": "What is a decorator?",
})
print(llm.invoke(messages).content)
```

### 5.4 `MessagesPlaceholder` (inject chat history)

```python
from langchain_core.prompts import MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder("history"),
    ("human", "{input}"),
])

prompt.invoke({
    "history": [HumanMessage("Hi, I'm Riya"), AIMessage("Hello Riya!")],
    "input": "What's my name?",
})
```

### 5.5 Few-shot prompting (teach by example)

```python
from langchain_core.prompts import FewShotChatMessagePromptTemplate

examples = [
    {"input": "happy", "output": "sad"},
    {"input": "tall",  "output": "short"},
]

example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"), ("ai", "{output}"),
])

few_shot = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt, examples=examples,
)

final = ChatPromptTemplate.from_messages([
    ("system", "Give the antonym of the word."),
    few_shot,
    ("human", "{input}"),
])

print((final | llm).invoke({"input": "fast"}).content)   # slow
```

### 5.6 Prompting techniques worth knowing

| Technique | Idea | Example |
|-----------|------|---------|
| **Zero-shot** | Just ask | "Classify this review." |
| **Few-shot** | Give examples first | Examples, then the real input |
| **Role prompting** | Assign a persona | "You are a tax expert..." |
| **Chain-of-thought** | Ask it to reason step by step | "Think step by step." |
| **Output formatting** | Specify structure | "Reply in JSON with keys..." |
| **Grounding** | Restrict to given context | "Answer only from the context." |

### 5.7 Prompt tips

- Be specific about **role, task, format, constraints**.
- Put variable data in clearly marked sections (`Context: ...`, `Question: ...`).
- Keep `temperature=0` for factual or extraction tasks.
- Save and version important prompts, since they act like code.

---

## 6. Chains

A **chain** links multiple components (prompt, model, parser, other chains) so that the output of one step becomes the input of the next. This is where the framework gets its name.

### 6.1 The basic chain: prompt, model, parser

Modern LangChain uses **LCEL**, where the `|` operator pipes steps together.

```python
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_template("Give me 3 facts about {topic}.")
chain = prompt | llm | StrOutputParser()

print(chain.invoke({"topic": "the Moon"}))
```

> In older tutorials this was `LLMChain(llm=llm, prompt=prompt)`. It is now legacy; use `prompt | llm | parser`.

Every chain supports `.invoke()`, `.stream()`, `.batch()` and the async versions.

### 6.2 Sequential chain (step 1 feeds step 2)

Example: write a topic report, then summarize it.

```python
report_prompt  = ChatPromptTemplate.from_template("Write a detailed report on {topic}.")
summary_prompt = ChatPromptTemplate.from_template("Summarize in 5 bullet points:\n\n{report}")

parser = StrOutputParser()

chain = (
    report_prompt | llm | parser
    | (lambda report: {"report": report})
    | summary_prompt | llm | parser
)

print(chain.invoke({"topic": "Solar energy"}))
```

### 6.3 Parallel chain (run branches at the same time)

```python
from langchain_core.runnables import RunnableParallel

notes_chain = ChatPromptTemplate.from_template("Make short notes on {text}") | llm | parser
quiz_chain  = ChatPromptTemplate.from_template("Make 3 quiz questions on {text}") | llm | parser

parallel = RunnableParallel(notes=notes_chain, quiz=quiz_chain)
result = parallel.invoke({"text": "Photosynthesis"})
print(result["notes"])
print(result["quiz"])
```

You can then merge both outputs with another step (`parallel | merge_prompt | llm | parser`).

### 6.4 Conditional chain (branching / routing)

Example: classify feedback as positive or negative, then reply accordingly.

```python
from langchain_core.runnables import RunnableBranch
from pydantic import BaseModel
from typing import Literal

class Sentiment(BaseModel):
    sentiment: Literal["positive", "negative"]

classifier = (
    ChatPromptTemplate.from_template("Classify the sentiment of: {feedback}")
    | llm.with_structured_output(Sentiment)
)

positive = ChatPromptTemplate.from_template("Write a thank-you reply to: {feedback}") | llm | parser
negative = ChatPromptTemplate.from_template("Write an apologetic reply to: {feedback}") | llm | parser

branch = RunnableBranch(
    (lambda x: x["sentiment"].sentiment == "positive", positive),
    (lambda x: x["sentiment"].sentiment == "negative", negative),
    lambda x: "Could not classify.",
)

chain = {
    "sentiment": classifier,
    "feedback": lambda x: x["feedback"],
} | branch

print(chain.invoke({"feedback": "The delivery was super fast, loved it!"}))
```

### 6.5 Useful runnable helpers

| Helper | Purpose |
|--------|---------|
| `RunnablePassthrough` | Pass input through unchanged |
| `RunnableLambda` | Wrap any Python function as a step |
| `RunnableParallel` | Run several steps at once |
| `RunnableBranch` | If/else routing |
| `.with_retry()`, `.with_fallbacks()` | Reliability |

```python
from langchain_core.runnables import RunnableLambda
word_count = RunnableLambda(lambda text: len(text.split()))
```

### 6.6 Types of chains (concept summary)

| Type | Flow |
|------|------|
| Simple | A → B → C |
| Sequential | Output of one becomes input of the next, with multiple LLM calls |
| Parallel | A and B run together, then merge |
| Conditional | Route to different chains based on a condition |

---

## 7. Indexes

LLMs don't know your private data. **Indexes** are the components that let you load, prepare and search your own documents. This is the core of RAG.

Indexes have four parts: **Document Loaders, Text Splitters, Vector Stores, Retrievers**.

```
Source ──► Loader ──► Splitter ──► Embedding ──► Vector Store ──► Retriever
```

### 7.1 Document loaders

Bring data from anywhere into a standard `Document` object (`page_content` + `metadata`).

```python
from langchain_community.document_loaders import (
    TextLoader, PyPDFLoader, WebBaseLoader, CSVLoader, DirectoryLoader
)

docs = TextLoader("notes.txt", encoding="utf-8").load()
docs = PyPDFLoader("book.pdf").load()                     # one Document per page
docs = WebBaseLoader("https://example.com/article").load()
docs = CSVLoader("data.csv").load()
docs = DirectoryLoader("./folder", glob="**/*.txt").load()

print(docs[0].page_content[:200])
print(docs[0].metadata)         # {'source': 'book.pdf', 'page': 0}
```

### 7.2 Text splitters

Why split? Context windows are limited, and smaller chunks make retrieval more precise.

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(docs)
```

| Splitter | Splits by |
|----------|-----------|
| `CharacterTextSplitter` | A single separator |
| `RecursiveCharacterTextSplitter` | Paragraphs, then sentences, then words (best default) |
| `MarkdownHeaderTextSplitter` | Markdown headings |
| Code splitters | Language syntax (Python, JS, ...) |
| Semantic splitters | Meaning changes (uses embeddings) |

**Rule of thumb**: chunk size 500–1500 characters, overlap 10–20%.

### 7.3 Vector stores

Store embeddings and run **similarity search**.

```python
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

vectorstore = FAISS.from_documents(chunks, OpenAIEmbeddings())

results = vectorstore.similarity_search("What is the refund policy?", k=3)
for r in results:
    print(r.page_content[:100], r.metadata)

vectorstore.save_local("faiss_index")                    # save
# FAISS.load_local("faiss_index", OpenAIEmbeddings(), allow_dangerous_deserialization=True)
```

Popular options: **FAISS** and **Chroma** (local), **Pinecone**, **Weaviate**, **Qdrant**, **pgvector** (hosted or production).

### 7.4 Retrievers

A retriever is an interface that takes a **query** and returns **relevant documents**. Any vector store can become one.

```python
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
docs = retriever.invoke("How do I cancel my order?")
```

| Retriever / mode | Idea |
|------------------|------|
| Similarity (default) | Top-k closest chunks |
| **MMR** (`search_type="mmr"`) | Relevant **and diverse** results |
| Multi-query | LLM rewrites the question several ways |
| Contextual compression | Trim retrieved chunks to the useful part |
| Hybrid (keyword + vector) | Combine BM25 and embeddings |

```python
retriever = vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": 4, "fetch_k": 20})
```

### 7.5 Putting it all together (RAG chain)

```python
from langchain_core.runnables import RunnablePassthrough

prompt = ChatPromptTemplate.from_template(
    "Answer using only this context. If unknown, say you don't know.\n\n"
    "Context:\n{context}\n\nQuestion: {question}"
)

def fmt(docs):
    return "\n\n".join(d.page_content for d in docs)

rag = (
    {"context": retriever | fmt, "question": RunnablePassthrough()}
    | prompt | llm | StrOutputParser()
)
print(rag.invoke("What is the refund policy?"))
```

---

## 8. Memory

LLMs are **stateless**: each call is independent. Without memory:

```
User: My name is Riya.        → "Nice to meet you, Riya!"
User: What's my name?         → "I don't know your name."   ✗
```

**Memory** stores past interactions and feeds them back into the next prompt.

### 8.1 Types of memory (classic concepts)

| Type | How it works | Pros | Cons |
|------|--------------|------|------|
| **Buffer** | Keep the whole conversation | Perfect recall | Grows without limit (cost, context overflow) |
| **Window buffer** | Keep the last *k* messages | Cheap and bounded | Forgets older info |
| **Summary** | LLM keeps a running summary | Compact for long chats | Loses detail, extra LLM calls |
| **Summary + buffer** | Summary of old plus recent messages verbatim | Good balance | More complex |
| **Entity / vector memory** | Store facts about entities or retrieve relevant past messages | Long-term memory | More setup |

### 8.2 Modern way: message history with a runnable

```python
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder("history"),
    ("human", "{input}"),
])

store = {}
def get_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

chat = RunnableWithMessageHistory(
    prompt | llm | StrOutputParser(),
    get_history,
    input_messages_key="input",
    history_messages_key="history",
)

cfg = {"configurable": {"session_id": "riya-1"}}
chat.invoke({"input": "Hi, my name is Riya."}, config=cfg)
print(chat.invoke({"input": "What's my name?"}, config=cfg))    # "Riya"
```

`session_id` keeps different users' conversations separate.

### 8.3 Window memory (keep the last N messages), done manually

```python
from langchain_core.messages import trim_messages

trimmer = trim_messages(max_tokens=500, strategy="last", token_counter=llm,
                        include_system=True)
chain = trimmer | prompt | llm
```

### 8.4 Persistent memory

`InMemoryChatMessageHistory` is lost when the program stops. For real apps store history in a database: Redis, SQLite/Postgres (`SQLChatMessageHistory`), MongoDB, and so on. For modern agents, **LangGraph checkpointers** do this (see below).

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent("openai:gpt-4o-mini", tools=[], checkpointer=InMemorySaver())
cfg = {"configurable": {"thread_id": "1"}}
agent.invoke({"messages": [("user", "I'm Riya")]}, cfg)
agent.invoke({"messages": [("user", "Who am I?")]}, cfg)
```

### 8.5 Choosing memory

- Short chatbot: full buffer
- Long chats on a budget: window or summary
- Remember facts across sessions: store in a DB / vector store
- Production agents: LangGraph checkpointers + a store

---

## 9. Agents

A chain follows a **fixed path** you design. An **agent** lets the LLM **decide** what to do next, which tools to call, and when to stop.

| | Chain | Agent |
|---|-------|-------|
| Steps | Predefined by you | Chosen by the LLM at runtime |
| Flexibility | Low (predictable) | High (can be unpredictable) |
| Tool use | Hard-coded | Dynamic |
| Best for | Known workflows | Open-ended tasks |

### 9.1 Key parts

1. **LLM**: the "brain" that reasons
2. **Tools**: functions it can call (search, calculator, API, DB, code runner)
3. **Loop**: think, act, observe, repeat until done
4. **(Optional)** Memory and guardrails

### 9.2 The ReAct loop (Reason + Act)

```
Question: What's the weather in Kolkata and multiply the temperature by 2?

Thought:      I need the weather first.
Action:       get_weather("Kolkata")
Observation:  31°C
Thought:      Now multiply 31 by 2.
Action:       multiply(31, 2)
Observation:  62
Thought:      I have the answer.
Final Answer: It's 31°C in Kolkata; doubled that is 62.
```

### 9.3 Creating tools

```python
from langchain_core.tools import tool

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""      # the docstring is what the LLM reads!
    return f"It's 31°C and humid in {city}."

@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b
```

> The **function name, type hints and docstring** become the tool's description. Write them clearly so the LLM knows when to use each tool.

You can also use ready-made tools: web search (Tavily, DuckDuckGo), Wikipedia, Python REPL, SQL database, and so on.

### 9.4 Building an agent

```python
from langchain.agents import create_agent

agent = create_agent(
    model="openai:gpt-4o-mini",
    tools=[get_weather, multiply],
    system_prompt="You are a helpful assistant. Use tools when needed.",
)

result = agent.invoke({
    "messages": [{"role": "user",
                  "content": "Weather in Kolkata, and multiply the temperature by 2?"}]
})
print(result["messages"][-1].content)
```

To see the reasoning steps:

```python
for step in agent.stream({"messages": [("user", "What's 12.5 x 8?")]}, stream_mode="values"):
    step["messages"][-1].pretty_print()
```

### 9.5 Manual tool calling (how it works under the hood)

```python
llm_with_tools = llm.bind_tools([get_weather, multiply])
msg = llm_with_tools.invoke("What's the weather in Delhi?")
print(msg.tool_calls)
# [{'name': 'get_weather', 'args': {'city': 'Delhi'}, 'id': '...'}]
```

The model **only requests** the call. Your code (or the agent framework) runs the function and sends the result back.

### 9.6 Agent best practices

- Give each tool a **clear name and docstring**.
- Keep the tool list **small and focused**.
- Set limits (max iterations) to avoid infinite loops.
- Add **human approval** for risky actions (sending email, deleting data).
- Validate tool inputs. Never let an agent run arbitrary code or SQL unsandboxed.
- For complex or controllable workflows, use **LangGraph**.
- Trace runs with **LangSmith** to debug.

---

## Cheat sheet

| Component | Core classes / functions | Remember |
|-----------|-------------------------|----------|
| **Models** | `init_chat_model`, `ChatOpenAI`, `OpenAIEmbeddings` | Swap providers in one line |
| **Prompts** | `PromptTemplate`, `ChatPromptTemplate`, `MessagesPlaceholder`, few-shot | Templates make prompts reusable |
| **Chains** | `prompt \| llm \| parser`, `RunnableParallel`, `RunnableBranch`, `RunnableLambda` | `\|` pipes output to input |
| **Indexes** | Loaders, `RecursiveCharacterTextSplitter`, `FAISS`/`Chroma`, `as_retriever()` | Load, split, embed, store, retrieve |
| **Memory** | `InMemoryChatMessageHistory`, `RunnableWithMessageHistory`, checkpointers | LLMs are stateless; you add the history |
| **Agents** | `@tool`, `create_agent`, `bind_tools` | LLM chooses the tools; loop until done |

### How they all fit together in one app

```
User question
   │
   ▼
Prompt ◄── Memory (chat history)
   ▲
   │  context
Index (retriever over your docs)
   │
   ▼
Model ──► decides to call a Tool? ──► Agent loop
   │
   ▼
Chain (parser / next steps) ──► Final answer
```

## Practice ideas

1. Make a chain that takes a topic and returns notes, then a quiz (parallel chain).
2. Build a "chat with your PDF" bot with memory (Indexes + Memory).
3. Build an agent with a calculator and a weather tool.
4. Add a sentiment router that replies differently to happy and angry customers (conditional chain).
5. Swap the same chain between OpenAI, Claude and a local Ollama model.

## Resources

- Docs: https://python.langchain.com
- LangGraph: https://langchain-ai.github.io/langgraph/
- LangSmith: https://smith.langchain.com