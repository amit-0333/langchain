<div align="center">

# ⛓️ Learning Chains in LangChain

**Prompt → LLM → Output: build pipelines, one chain type at a time**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-LCEL-1C3C3C)
![NVIDIA NIM](https://img.shields.io/badge/NVIDIA-NIM%20Endpoints-76B900?logo=nvidia&logoColor=white)

</div>

---

## 📚 Contents

| # | Topic | Idea |
|---|-------|------|
| 1 | [What & Why](#-1-what--why) | Why chains exist |
| 2 | [The Pipeline](#-2-the-pipeline) | Input → Prompt → LLM → Output |
| 3 | [Setup](#-3-setup) | Install, API key, models |
| 4 | [Simple Chain](#-4-simple-chain) | One straight line |
| 5 | [Sequential Chain](#-5-sequential-chain) | Output feeds the next step |
| 6 | [Parallel Chain](#-6-parallel-chain) | Run branches at the same time, then merge |
| 7 | [Conditional Chain](#-7-conditional-chain) | Choose a path at runtime |
| 8 | [Cheat Sheet](#-8-cheat-sheet) | Quick reference |
| 9 | [Troubleshooting](#-9-troubleshooting) | Errors we actually hit |

---

## 💡 1. What & Why

An LLM on its own only turns text into text. Real **LLM apps** need several steps: format the input, call the model, clean the result, maybe call a model again. A **chain** connects those steps into one **pipeline**.

| Benefit | Meaning |
|---------|---------|
| ♻️ Reusable | Build a step once, use it anywhere |
| 🧩 Composable | Every step shares one interface, so steps can be swapped |
| 🧹 Less glue code | Data flows from step to step automatically |
| 🔌 One API | `invoke`, `batch` and `stream` work on the whole pipeline |

## 🔄 2. The Pipeline

```mermaid
flowchart LR
    I["📥 Input"] --> P["📝 Prompt Template"]
    P --> L["🤖 LLM"]
    L --> O["📤 Output Parser"]
    O --> R["✅ Result"]
```

| Step | Role |
|------|------|
| **Input** | Raw data, e.g. `{"topic": "black holes"}` |
| **Prompt Template** | Turns input into a full prompt using placeholders |
| **LLM** | Generates the text |
| **Output Parser** | Cleans the response (for example into a plain string) |

Every component is a **Runnable**, so each supports `invoke()`:

```python
prompt.invoke({"topic": "black holes"})   # runs one step on one input
```

## ⚙️ 3. Setup

```bash
pip install langchain langchain-core langchain-nvidia-ai-endpoints python-dotenv grandalf
```

Create a `.env` file (never commit it):

```env
NVIDIA_API_KEY=nvapi-your-key-here
```

Add `.env` to `.gitignore`:

```gitignore
.env
venv/
__pycache__/
```

Shared setup used by all examples below:

```python
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_nvidia_ai_endpoints import ChatNVIDIA

load_dotenv()

model1 = ChatNVIDIA(
    model="nvidia/nemotron-3.5-lightning-30b-a3b",
    temperature=0.5,
    max_completion_tokens=2048,
)
model2 = ChatNVIDIA(
    model="nvidia/nemotron-3.5-super-vl-120b-a12b",
    temperature=0.5,
    max_completion_tokens=2048,
)

parser = StrOutputParser()
```

> ⚠️ Use `model=`, **not** `model_name=`. A wrong parameter name silently falls back to a default model that may be retired.

> 💡 Free model lists change often. Open a model on [build.nvidia.com](https://build.nvidia.com), click **View Code**, and copy the exact ID.

## 🔗 4. Simple Chain

One straight line: prompt → model → parser.

```mermaid
flowchart LR
    A["input"] --> B["prompt"] --> C["model"] --> D["parser"] --> E["output"]
```

```python
prompt = PromptTemplate.from_template("Explain {topic} in simple words.")

chain = prompt | model1 | parser

print(chain.invoke({"topic": "black holes"}))
chain.get_graph().print_ascii()   # draw the chain (needs grandalf)
```

## ➡️ 5. Sequential Chain

The output of one step becomes the input of the next.

```mermaid
flowchart LR
    A["topic"] --> B["prompt1 → model → parser"] --> C["prompt2 → model → parser"] --> D["summary"]
```

```python
prompt1 = PromptTemplate.from_template("Write a detailed report on {topic}.")
prompt2 = PromptTemplate.from_template("Summarize in 5 bullet points:\n{text}")

chain = (
    prompt1 | model1 | parser
    | (lambda text: {"text": text})   # map output to the next prompt's variable
    | prompt2 | model1 | parser
)

print(chain.invoke({"topic": "climate change"}))
```

## ⚡ 6. Parallel Chain

Run branches **at the same time** on the same input, then optionally merge.

```mermaid
flowchart LR
    A["text"] --> B["prompt1 → model1 → parser"]
    A --> C["prompt2 → model2 → parser"]
    B -->|notes| D["prompt3 → model1 → parser"]
    C -->|quiz| D
    D --> E["final document"]
```

```python
from langchain_core.runnables import RunnableParallel

prompt1 = PromptTemplate.from_template("Write short notes on:\n{text}")
prompt2 = PromptTemplate.from_template("Write 3 quiz questions on:\n{text}")
prompt3 = PromptTemplate.from_template(
    "Merge into one document.\n\nNOTES:\n{notes}\n\nQUIZ:\n{quiz}"
)

parallel_chain = RunnableParallel({
    "notes": prompt1 | model1 | parser,
    "quiz":  prompt2 | model2 | parser,
})

merge_chain = prompt3 | model1 | parser

chain = parallel_chain | merge_chain
print(chain.invoke({"text": "Photosynthesis is how plants make food..."}))
```

**Remember**
- `RunnableParallel` returns a dict: `{"notes": ..., "quiz": ...}`
- Those keys must match the placeholders in `prompt3`: `{notes}` and `{quiz}`
- Branches can use different models, and the merge step can use any model

## 🔀 7. Conditional Chain

Pick a different path depending on an intermediate result.

```mermaid
flowchart LR
    A["feedback"] --> B["classify sentiment"]
    B -->|positive| C["thank-you reply"]
    B -->|negative| D["apology reply"]
```

```python
from langchain_core.runnables import RunnableBranch, RunnablePassthrough

classify = (
    PromptTemplate.from_template(
        "Classify the sentiment as 'positive' or 'negative'. One word only.\n{feedback}"
    )
    | model1 | parser
)

positive = PromptTemplate.from_template("Write a thank-you reply to: {feedback}") | model1 | parser
negative = PromptTemplate.from_template("Write an apology reply to: {feedback}") | model1 | parser

branch = RunnableBranch(
    (lambda x: "positive" in x["sentiment"].lower(), positive),
    negative,   # default branch
)

chain = RunnablePassthrough.assign(sentiment=classify) | branch

print(chain.invoke({"feedback": "This is a beautiful phone"}))
```

## 🧾 8. Cheat Sheet

| Chain | Idea | Building block |
|-------|------|----------------|
| Simple | One linear flow | `prompt \| model \| parser` |
| Sequential | Output feeds next step | `\|` plus a mapping lambda |
| Parallel | Many branches at once | `RunnableParallel` |
| Conditional | Choose a path at runtime | `RunnableBranch` |

| Method | Does |
|--------|------|
| `invoke(x)` | Run on one input |
| `batch([x, y])` | Run on many inputs |
| `stream(x)` | Stream output as it is generated |

Current import paths:

```python
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableBranch, RunnablePassthrough
```

## 🛠️ 9. Troubleshooting

| Problem | Cause | Fix |
|---------|-------|-----|
| `ImportError: Install grandalf` | Optional package for drawing graphs | `pip install grandalf` |
| Warning `model_name is not default parameter` | Wrong parameter name | Use `model=` |
| `[410] Gone` | Model retired | Choose another model |
| `[404] Not Found` | Model removed or deprecated | Choose another model |
| `[401] Unauthorized` | Missing or invalid API key | Set `NVIDIA_API_KEY` in `.env` and call `load_dotenv()` |
| `ConnectionResetError 10054` | Network, VPN, proxy or firewall dropped the connection | Check `Test-NetConnection integrate.api.nvidia.com -Port 443`, then retry |

Automatic retries for flaky connections:

```python
import requests

model1 = ChatNVIDIA(model="nvidia/nemotron-3.5-lightning-30b-a3b").with_retry(
    retry_if_exception_type=(requests.exceptions.ConnectionError,),
    stop_after_attempt=4,
    wait_exponential_jitter=True,
)
```

The free tier is rate limited (about 40 requests per minute), so add `time.sleep()` when looping.

---

## 🗺️ Learning Path

`Recap` → `What & Why` → `Simple` → `Sequential` → `Parallel` → `Conditional`