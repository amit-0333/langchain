# LangChain Notes: Prompts

Notes on how prompts work in LangChain, using hosted NVIDIA endpoints (no model downloads).

## Contents

1. [Recap](#1-recap)
2. [A mistake from my side!](#2-a-mistake-from-my-side)
3. [What are Prompts](#3-what-are-prompts)
4. [Static vs Dynamic Prompts](#4-static-vs-dynamic-prompts)
5. [Prompt Template](#5-prompt-template)
6. [Messages](#6-messages)
7. [Chat Prompt Templates](#7-chat-prompt-templates)
8. [Message Placeholder](#8-message-placeholder)

---

## Setup

```powershell
pip install -r requirements.txt
```

`.env` (one key covers every NVIDIA hosted model):

```
NVIDIA_API_KEY=nvapi-xxxxxxxxxxxxxxxx
```

Model used in all examples:

```python
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from dotenv import load_dotenv

load_dotenv()

chat = ChatNVIDIA(
    model="nvidia/nemotron-3.5-lightning-30b-a3b",
    temperature=0.5,
    max_tokens=2048,
    timeout=60,   # without this, a stalled request can hang forever
)
```

---

## 1. Recap

Before prompts, the pieces covered so far:

- **Chat models**: take messages in, return a message out (`ChatNVIDIA`)
- **Embedding models**: turn text into vectors (`NVIDIAEmbeddings`)
- **LLMs**: plain text in, text out. Chat models are used for this too

Every model is called with `.invoke(...)`. The input to that call is the **prompt**.

---

## 2. A mistake from my side!

> Fill this in with your own words, since this is the most useful section for future you.

Mistakes I hit while learning this (add yours here):

| Mistake | Fix |
|---|---|
| `python run file.py` | Use `python file.py`. `run` is not part of the command |
| `pip install requirements.txt` | Use `pip install -r requirements.txt` |
| Typed `input` into `chat.invoke("hardcoded text")` and ignored the variable | Pass the variable: `chat.invoke(user_input)` |
| Ran Streamlit with `python app.py` | Use `streamlit run app.py` |
| Used a display name as the model | Use the exact ID, e.g. `nvidia/nemotron-3.5-lightning-30b-a3b` |
| Used a retired model (410 error) | Pick another ID and test it |

---

## 3. What are Prompts

A **prompt** is the input you send to a model. It tells the model what to do, in what style, and with what information.

```python
res = chat.invoke("Explain what an embedding is in one sentence.")
print(res.content)
```

Good prompts usually state:

- the **task** (summarize, translate, explain)
- the **context** (the text to work on)
- the **format** (length, style, bullets or paragraphs)
- the **rules** (what to do if information is missing)

---

## 4. Static vs Dynamic Prompts

**Static prompt**: fixed text, the same every time.

```python
res = chat.invoke("What is machine learning?")
```

**Dynamic prompt**: has slots filled at run time (user input, selected options).

```python
topic = "machine learning"
res = chat.invoke(f"Explain {topic} to a beginner.")
```

| | Static | Dynamic |
|---|---|---|
| Changes per request | No | Yes |
| Reusable | No | Yes |
| Easy to validate / version | Hard | Easy with templates |

Plain f-strings work, but they can fail silently (typos, missing values). `PromptTemplate` checks that all variables are provided.

---

## 5. Prompt Template

`PromptTemplate` is a string with `{placeholders}`, filled in later.

```python
from langchain_core.prompts import PromptTemplate

template = PromptTemplate(
    template="""Please summarize the research paper titled "{paper_input}" with the following specifications:
Explanation Style: {style_input}
Explanation Length: {length_input}
1. Mathematical Details:
   - Include relevant mathematical equations if present in the paper.
   - Explain the mathematical concepts using simple, intuitive code snippets where applicable.
2. Analogies:
   - Use relatable analogies to simplify complex ideas.
If certain information is not available in the paper, respond with: "Insufficient information available" instead of guessing.
Ensure the summary is clear, accurate, and aligned with the provided style and length.""",
    input_variables=["paper_input", "style_input", "length_input"],
)

prompt = template.format(
    paper_input="Attention Is All You Need",
    style_input="Beginner-Friendly",
    length_input="Short (1-2 paragraphs)",
)

print(chat.invoke(prompt).content)
```

Key points:

- Names in `input_variables` must match the `{names}` in the template, or you get a `KeyError`.
- `.format(...)` returns the final string.
- Shorter way using a **chain**:

```python
chain = template | chat
res = chain.invoke({
    "paper_input": "Attention Is All You Need",
    "style_input": "Technical",
    "length_input": "Medium (3-5 paragraphs)",
})
print(res.content)
```

The model only sees the paper's **title**, not the paper itself, so it answers from training data and can be wrong. Feeding in the real text is what RAG (embeddings plus retrieval) is for.

### Streamlit version

```python
import streamlit as st

paper_input = st.selectbox("Select Research Paper Name", ["Attention Is All You Need", "BERT"])
style_input = st.selectbox("Select Explanation Style", ["Beginner-Friendly", "Technical"])
length_input = st.selectbox("Select Explanation Length", ["Short (1-2 paragraphs)", "Long"])

if st.button("Summarize"):
    try:
        with st.spinner("Thinking..."):
            res = (template | chat).invoke({
                "paper_input": paper_input,
                "style_input": style_input,
                "length_input": length_input,
            })
        st.write(res.content)
    except Exception as e:
        st.error(f"Error: {e}")
```

Run with `streamlit run app.py` (not `python app.py`).

---

## 6. Messages

Chat models work with **messages**, each with a role:

| Class | Role | Purpose |
|---|---|---|
| `SystemMessage` | system | Sets behaviour and rules ("You are a helpful assistant") |
| `HumanMessage` | user | What the user says |
| `AIMessage` | assistant | What the model replied earlier |

```python
from langchain_core.messages import SystemMessage, HumanMessage

messages = [
    SystemMessage(content="You are a helpful assistant that explains things simply."),
    HumanMessage(content="What is an embedding?"),
]

res = chat.invoke(messages)
print(res.content)
```

Keeping a conversation means appending the reply and the next question:

```python
from langchain_core.messages import AIMessage

messages.append(AIMessage(content=res.content))
messages.append(HumanMessage(content="Give me an example."))
res = chat.invoke(messages)
```

The model has no memory of its own, so you must send the whole history every time.

---

## 7. Chat Prompt Templates

`ChatPromptTemplate` is a template for a **list of messages**, with placeholders.

```python
from langchain_core.prompts import ChatPromptTemplate

chat_template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful {domain} expert."),
    ("human", "Explain {topic} in simple terms."),
])

prompt = chat_template.invoke({"domain": "machine learning", "topic": "overfitting"})
res = chat.invoke(prompt)
print(res.content)

# or as a chain
chain = chat_template | chat
print(chain.invoke({"domain": "physics", "topic": "entropy"}).content)
```

**Gotcha:** use `("system", "...")` tuples when you need `{variables}`. If you pass `SystemMessage(...)` or `HumanMessage(...)` objects inside the template, the placeholders are **not** filled in.

---

## 8. Message Placeholder

`MessagesPlaceholder` reserves a spot in the template for a **whole list of messages** that is filled at run time, usually the chat history.

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

chat_template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful customer support agent."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{query}"),
])

chat_history = [
    HumanMessage(content="Where is my order?"),
    AIMessage(content="Your order is on the way and arrives tomorrow."),
]

prompt = chat_template.invoke({
    "chat_history": chat_history,
    "query": "Can I change the delivery address?",
})

res = chat.invoke(prompt)
print(res.content)
```

Why use it:

- The history can have any length, so you don't hard-code each message.
- The template keeps the same shape: system rules, then history, then the new question.
- It's the building block for chatbots with memory.

A simple chat loop:

```python
chat_history = []
chain = chat_template | chat

while True:
    query = input("You: ")
    if query.lower() in ("exit", "quit"):
        break
    res = chain.invoke({"chat_history": chat_history, "query": query})
    print("AI:", res.content)
    chat_history.append(HumanMessage(content=query))
    chat_history.append(AIMessage(content=res.content))
```

---

## Quick Reference

| Need | Use |
|---|---|
| One text prompt with variables | `PromptTemplate` |
| Role-based messages with variables | `ChatPromptTemplate.from_messages([...])` |
| Insert chat history | `MessagesPlaceholder(variable_name="chat_history")` |
| Build the message list by hand | `SystemMessage`, `HumanMessage`, `AIMessage` |
| Connect template to model | `template \| chat` |

## Troubleshooting

| Problem | Cause / Fix |
|---|---|
| `[410] Gone` | The model is retired. Choose another ID |
| `[404] Not Found` | Wrong or unavailable model ID |
| `KeyError` on a template | A `{variable}` has no matching value |
| App stuck on "Thinking..." | Add `timeout=60` to `ChatNVIDIA` |
| Output in terminal, not browser | Run with `streamlit run`, not `python` |