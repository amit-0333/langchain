<div align="center">

# 🧩 Runnables in LangChain

**Why chains were not enough, what a Runnable is, and how to use it**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-Runnables%20%2F%20LCEL-1C3C3C)
![NVIDIA NIM](https://img.shields.io/badge/NVIDIA-NIM%20Endpoints-76B900?logo=nvidia&logoColor=white)

</div>

---

## ⚡ In one minute

A **Runnable** is built on three ideas:

| # | Idea | Meaning |
|---|------|---------|
| 1 | 🧱 **Unit of work** | One step: takes an input, does something, returns an output |
| 2 | 🔌 **Common interface** | Every step has the same methods: `invoke`, `batch`, `stream` and async versions |
| 3 | 🔗 **Connect** | Steps join with `\|`, and the joined result is again a Runnable |

> **Mental model:** LEGO bricks. Every brick has the same studs, so any brick fits any other, and a finished model can itself be used as a brick.

```
 Prompt  |  Model  |  Parser      ← three Runnables
 └─────────────────────────┘
      one new Runnable            ← same interface, can be connected again
```

---

## 📚 Contents

**Part 1: WHY**
1. [Why chains were created](#-1-why-chains-were-created)
2. [The problem: code base growth and no communication](#-2-the-problem-code-base-growth-and-no-communication)
3. [The wrong fix and the fresh start](#-3-the-wrong-fix-and-the-fresh-start)

**Part 2: WHAT**

4. [What is a Runnable?](#-4-what-is-a-runnable)
5. [Unit of work](#-5-unit-of-work)
6. [Common interface](#-6-common-interface)
7. [Connect](#-7-connect)

**Part 3: HOW**

8. [Setup](#-8-setup)
9. [Using the interface](#-9-using-the-interface)
10. [Building blocks](#-10-building-blocks)

**Part 4: OTHERS**

11. [Extra features](#-11-extra-features)
12. [Old chains vs Runnables](#-12-old-chains-vs-runnables)
13. [Common mistakes](#-13-common-mistakes)
14. [Cheat sheet](#-14-cheat-sheet)

---

# Part 1: WHY

## 💡 1. Why chains were created

Every LLM app repeats the same kind of work: format a prompt, call a model, clean the output, fetch documents. Rewriting that for every app is slow and error-prone.

So **chains** were created:

```
 Chains
   │
   ▼
 use cases        (Q&A, chatbots, SQL, summaries, routing ...)
   │
   ▼
 reuse the task   (do not rewrite the same steps every time)
   │
   ▼
 chain            (a ready-made, reusable pipeline)
```

For each common use case, LangChain shipped a **dedicated chain class**.

## 🔥 2. The problem: code base growth and no communication

Each new use case meant a **new chain class**:

| Chain | What it does |
|-------|--------------|
| `LLMChain` | Basic chain: calls an LLM with a prompt template |
| `SequentialChain` | Chains multiple LLM calls in a specific sequence |
| `SimpleSequentialChain` | A simplified `SequentialChain` for easier use |
| `ConversationalRetrievalChain` | Conversational Q&A with memory and retrieval |
| `RetrievalQA` | Fetches relevant documents, then asks an LLM |
| `RouterChain` | Directs queries to different chains based on intent |
| `MultiPromptChain` | Uses different prompts for different intents |
| `HydeChain` | Generates hypothetical answers to improve retrieval |
| `AgentExecutorChain` | Orchestrates tools and actions using an agent |
| `SQLDatabaseChain` | Answers natural language questions over a SQL database |

The list kept growing, and it caused real problems:

| Problem | Why it hurt |
|---------|-------------|
| 📦 **Huge code base** | Dozens of chain classes to maintain |
| 🔌 **No seamless communication** | One chain's output did not match the next chain's input |
| 🧠 **Hard to learn** | Every chain had its own inputs, outputs and setup |
| 🏷️ **Inconsistent methods** | `run`, `__call__`, `invoke` and different input keys |
| 🔁 **Repeated features** | Streaming, async and batching rebuilt for each chain |
| 🛠️ **Hard to customize** | Changing behavior often meant subclassing a chain |

## 🩹 3. The wrong fix and the fresh start

Because chains could not talk to each other smoothly, the first reaction was to **write more code to connect them**: helper functions, adapters, and even more chain classes (`SequentialChain`, `SimpleSequentialChain` and `RouterChain` are all attempts to wire chains together).

That made things worse: more code, more special cases, still no smooth communication. The team **realized this was a mistake and started again**.

```
  many chains
      │
      ▼
  they can't talk to each other smoothly
      │
      ▼
  write more functions / glue to connect them ◀──┐
      │                                          │
      ▼                                          │
  code base grows even more, still messy ────────┘
      │
      ▼
  "this approach is a mistake"
      │
      ▼
  start again  ──▶  one rule: every step speaks the same language
      │
      ▼
  Runnables
```

---

# Part 2: WHAT

## 🧠 4. What is a Runnable?

> A **Runnable** is a standard building block: **a unit of work with a common interface that can be connected to other Runnables.**

Almost everything in LangChain is a Runnable:

| Component | Takes in | Gives out |
|-----------|----------|-----------|
| `PromptTemplate` | dict, e.g. `{"topic": "..."}` | a prompt value |
| Chat model (`ChatNVIDIA`) | prompt value, string or messages | an `AIMessage` |
| `StrOutputParser` | an `AIMessage` | a plain `str` |
| Retriever | a query string | a list of documents |
| `RunnableLambda` | anything | anything (your function) |
| **A whole chain** | depends on its first step | depends on its last step |

The last row is the key point: a chain made of Runnables **is** a Runnable.

### 🏷️ Two types of Runnables

| Type | What it is | Examples |
|------|------------|----------|
| **Task-specific Runnables** | Core LangChain components that each do one specific job, turned into Runnables | `PromptTemplate`, chat models (`ChatNVIDIA`), output parsers, retrievers |
| **Runnable primitives** | Generic building blocks that don't do an AI task themselves. They control **how other Runnables are connected and run** | `RunnableSequence`, `RunnableParallel`, `RunnableBranch`, `RunnableLambda`, `RunnablePassthrough` |

```
 Task-specific (do a job)            Primitives (connect them)
 ┌──────────────────┐                ┌──────────────────────────────────────┐
 │ PromptTemplate   │                │ RunnableSequence     one after another│
 │ ChatNVIDIA       │ ── plug into ─▶│ RunnableParallel     side by side     │
 │ StrOutputParser  │                │ RunnableBranch       choose a path    │
 │ Retriever        │                │ RunnableLambda       custom function  │
 └──────────────────┘                │ RunnablePassthrough  pass data along  │
                                     └──────────────────────────────────────┘
```

**Simple way to remember:** task-specific Runnables are the bricks that do the work, and primitives decide how the bricks are arranged (in a line, side by side, or with a choice).

## 🧱 5. Unit of work

A Runnable does **one job**: it takes an **input**, does **something**, and returns an **output**.

```
   input ──▶ [ Runnable ] ──▶ output
```

Each step is small, focused and replaceable. Data changes shape as it moves along the pipeline:

```
 {"topic": "black holes"}
          │
          ▼
   PromptTemplate        dict            →  prompt value
          │
          ▼
   ChatNVIDIA            prompt value    →  AIMessage
          │
          ▼
   StrOutputParser       AIMessage       →  str
          │
          ▼
   "Black holes are ..."
```

## 🔌 6. Common interface

Every Runnable offers the **same methods**, no matter what it does inside:

| Method | What it does |
|--------|--------------|
| `invoke(x)` | Run on **one** input |
| `batch([x, y, z])` | Run on **many** inputs |
| `stream(x)` | Return output **piece by piece** as it is generated |
| `ainvoke`, `abatch`, `astream` | **Async** versions of the three above |

Why this matters: you learn the interface **once**, and it works on a prompt, a model, a parser or a 10-step pipeline. You also get streaming, batching and async **for free** on anything you build.

## 🔗 7. Connect

Runnables join with the **pipe operator `|`**. This style is called **LCEL** (LangChain Expression Language).

```python
chain = prompt | model | parser
```

What happens:

1. `a | b` creates a `RunnableSequence`.
2. The **output of `a` becomes the input of `b`**.
3. The result is itself a Runnable, so you can keep connecting it or put it inside another chain.

```
   prompt | model | parser
   └──────────┬──────────┘
        RunnableSequence  ◀── still a Runnable, with invoke / batch / stream
```

Because every step follows the same interface, **no glue code is needed**. That is exactly the problem from Part 1, solved.

---

# Part 3: HOW

## ⚙️ 8. Setup

```bash
pip install langchain langchain-core langchain-nvidia-ai-endpoints python-dotenv grandalf
```

`.env` (never commit this file):

```env
NVIDIA_API_KEY=nvapi-your-key-here
```

Shared code used in the examples below:

```python
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_nvidia_ai_endpoints import ChatNVIDIA

load_dotenv()

model = ChatNVIDIA(
    model="nvidia/nemotron-3.5-lightning-30b-a3b",
    temperature=0.5,
    max_completion_tokens=2048,
)
parser = StrOutputParser()
prompt = PromptTemplate.from_template("Explain {topic} in simple words.")
```

> Use `model=`, **not** `model_name=`. A wrong parameter name silently falls back to a default model that may be retired.

## 🚀 9. Using the interface

**Step by step, by hand** (this is what `|` does for you):

```python
step1 = prompt.invoke({"topic": "black holes"})   # prompt value
step2 = model.invoke(step1)                        # AIMessage
step3 = parser.invoke(step2)                       # str
```

**Connected** (same result, one line):

```python
chain = prompt | model | parser
print(type(chain).__name__)                        # RunnableSequence
print(chain.invoke({"topic": "black holes"}))
```

**Batch, stream and async** all work on the same chain:

```python
# many inputs
chain.batch(
    [{"topic": "gravity"}, {"topic": "atoms"}],
    config={"max_concurrency": 2},                 # limit parallel calls
)

# streaming
for chunk in chain.stream({"topic": "photosynthesis"}):
    print(chunk, end="", flush=True)

# async
import asyncio

async def main():
    print(await chain.ainvoke({"topic": "electricity"}))

asyncio.run(main())
```

## 🧰 10. Building blocks

These are the **Runnable primitives**: they connect and control the task-specific Runnables.

| Block | Purpose | Example |
|-------|---------|---------|
| **RunnableSequence** | Steps one after another (made by `\|`) | `prompt \| model \| parser` |
| **RunnableParallel** | Run branches at the same time | `RunnableParallel(a=chain1, b=chain2)` |
| **RunnableLambda** | Turn a Python function into a step | `RunnableLambda(len)` |
| **RunnablePassthrough** | Pass input through unchanged, or add keys | `RunnablePassthrough.assign(x=chain)` |
| **RunnableBranch** | Pick a path with conditions | `RunnableBranch((cond, chain_a), chain_b)` |

**Custom logic is a small function, not a new class:**

```python
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

word_count = RunnableLambda(lambda text: len(text.split()))

chain = (
    prompt | model | parser
    | {"text": RunnablePassthrough(), "words": word_count}   # dict becomes RunnableParallel
)

print(chain.invoke({"topic": "black holes"}))
# {'text': '...explanation...', 'words': 120}
```

**Automatic conversion inside a `|` pipeline:**

| You write | LangChain treats it as |
|-----------|------------------------|
| a Python function | `RunnableLambda` |
| a dict | `RunnableParallel` |

**Parallel and conditional examples:**

```python
from langchain_core.runnables import RunnableParallel, RunnableBranch

# Parallel: same input, two branches at once
parallel = RunnableParallel(
    notes=PromptTemplate.from_template("Short notes on {topic}") | model | parser,
    quiz=PromptTemplate.from_template("3 quiz questions on {topic}") | model | parser,
)

# Conditional: choose a path
branch = RunnableBranch(
    (lambda x: "positive" in x["sentiment"].lower(), positive_chain),
    negative_chain,                      # default
)
```

---

# Part 4: OTHERS

## ✨ 11. Extra features

Because everything shares one interface, these extras work on **any** Runnable.

| Feature | How | Why it helps |
|---------|-----|--------------|
| ♻️ **Retry** | `model.with_retry(stop_after_attempt=3)` | Recover from network errors |
| 🛟 **Fallbacks** | `model1.with_fallbacks([model2])` | Switch to a backup if one fails |
| 🏷️ **Config** | `invoke(x, config={...})` | Names, tags, metadata, concurrency |
| 📌 **Bind** | `model.bind(...)` | Fix extra arguments on a step |
| 🧮 **Assign** | `RunnablePassthrough.assign(key=chain)` | Add a computed key to the data |
| 🗺️ **Inspect** | `chain.get_graph().print_ascii()` | Draw the pipeline (needs `grandalf`) |
| 📋 **Schemas** | `input_schema`, `output_schema` | See what goes in and out |
| 🔭 **Tracing** | Works with LangSmith through callbacks | Debug each step |

Retry and fallbacks are very handy with free endpoints that sometimes return `503` or drop connections:

```python
import requests

model_a = ChatNVIDIA(model="nvidia/nemotron-3.5-lightning-30b-a3b")
model_b = ChatNVIDIA(model="minimaxai/minimax-m3.1-flash")

robust = model_a.with_retry(
    retry_if_exception_type=(requests.exceptions.ConnectionError,),
    stop_after_attempt=3,
).with_fallbacks([model_b])

chain = prompt | robust | parser       # still a normal Runnable
```

Naming a run for easier debugging:

```python
chain.invoke(
    {"topic": "gravity"},
    config={"run_name": "explain_chain", "tags": ["learning"], "metadata": {"day": 1}},
)
```

## 🔁 12. Old chains vs Runnables

Many old chain classes are deprecated in favor of Runnables, LCEL and LangGraph. Check the docs for your installed version.

| Old chain class | Runnable approach |
|-----------------|-------------------|
| `LLMChain` | `prompt \| model \| parser` |
| `SequentialChain` / `SimpleSequentialChain` | Join steps with `\|`, map keys with `RunnableLambda` |
| `RouterChain` / `MultiPromptChain` | `RunnableBranch` (or a routing `RunnableLambda`) |
| `RetrievalQA` / `ConversationalRetrievalChain` | `retriever \| prompt \| model \| parser` |
| `HydeChain` | A small chain that writes a hypothetical answer, followed by the retriever |
| `AgentExecutorChain` | LangGraph agents |
| `SQLDatabaseChain` | An LCEL chain or a LangGraph SQL agent |

Same task, before and after:

```python
# OLD (legacy, deprecated): a dedicated class with its own API
from langchain.chains import LLMChain
chain = LLMChain(llm=model, prompt=prompt)
chain.run(topic="black holes")

# NEW: Runnables, same interface as everything else
chain = prompt | model | parser
chain.invoke({"topic": "black holes"})
```

## ⚠️ 13. Common mistakes

| Mistake | What happens | Fix |
|---------|--------------|-----|
| Wrong dict keys | `KeyError` or missing-variable error | Keys must match the next prompt's `{placeholders}` |
| Passing a string to a prompt that expects a dict | Input error | `chain.invoke({"topic": "..."})` |
| Forgetting `\| parser` | Output is an `AIMessage`, not text | Add `StrOutputParser()` |
| Expecting streaming after a plain `RunnableLambda` | Streaming pauses at that step, because the function needs the full input first | Put lambdas at the end, or accept the pause |
| `model_name=` instead of `model=` | Falls back to a default, maybe retired, model | Use `model=` |
| Old imports (`langchain.schema...`) | Import errors on new versions | Use `langchain_core...` |

## 🧾 14. Cheat sheet

```
 Why?      chains reuse tasks → one class per use case → huge code base
           chains can't communicate → glue code → mistake → start again
 What?     Runnable = unit of work + common interface + connect
 How?      prompt | model | parser      (LCEL, the pipe operator)
 Methods   invoke · batch · stream · ainvoke · abatch · astream
 Types     task-specific: PromptTemplate · model · parser · retriever
           primitives:    Sequence · Parallel · Branch · Lambda · Passthrough
 Extras    with_retry · with_fallbacks · config · bind · get_graph
```

| Concept | One-line answer |
|---------|-----------------|
| Unit of work | One step: input in, output out |
| Common interface | Same methods on every step |
| Connect | `\|` joins steps, and the result is a Runnable too |

**Takeaway:** chains solved the problem of repeating work, but one class per use case did not scale, and glue code made it worse. Runnables are the fresh start: small blocks that all work and connect the same way.

---

## 🗺️ Learning Path

`Recap` → `The Why` → **`Runnables`** → `Simple` → `Sequential` → `Parallel` → `Conditional`