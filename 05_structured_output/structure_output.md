# LangChain: Structured Output

1. [What is structured output?](#1-what-is-structured-output)
2. [Why do we need structured output?](#2-why-do-we-need-structured-output)
3. [Ways to get structured output](#3-ways-to-get-structured-output)
4. [`with_structured_output`](#4-with_structured_output)
5. [Output parsers (for models without native support)](#5-output-parsers)
6. [Case study: dataset generation](#6-case-study-dataset-generation)
7. [Cheat sheet](#cheat-sheet)
8. [Practice ideas](#practice-ideas)

> Version note: examples use the modern LangChain style (`init_chat_model`, Pydantic v2). Provider support for each method varies, so check the docs for your model if something errors.

Setup:

```bash
pip install langchain langchain-openai pydantic pandas
export OPENAI_API_KEY="sk-..."
```

```python
from langchain.chat_models import init_chat_model
llm = init_chat_model("gpt-4o-mini", model_provider="openai", temperature=0)
```

---

## 1. What is structured output?

**Structured output** means making a language model return its answer in a **well-defined data format** (for example JSON) instead of free-form text. That makes the output easy to **parse** and use **programmatically**.

```
Normal flow:      text (prompt) ──► LLM ──► response ──► text
Structured flow:  text (prompt) ──► LLM ──► response ──► structured data (JSON / object)
```

### Example: travel itinerary

**Prompt**

> Can you create a one-day travel itinerary for Paris?

**Unstructured response** (plain text, hard for code to use)

```
Here's a suggested itinerary:
Morning: Visit the Eiffel Tower.
Afternoon: Walk through the Louvre Museum.
Evening: Enjoy dinner at a Seine riverside café.
```

**JSON-enforced (structured) response**

```json
[
  {"time": "Morning",   "activity": "Visit the Eiffel Tower"},
  {"time": "Afternoon", "activity": "Walk through the Louvre Museum"},
  {"time": "Evening",   "activity": "Enjoy dinner at a Seine riverside café"}
]
```

Each item has the same **keys** (`time`, `activity`), so a program can loop over it, filter it, or store it in a database.

---

## 2. Why do we need structured output?

LLMs naturally talk in sentences. Real applications need **data**.

| Need | Why plain text fails | What structured output gives |
|------|---------------------|------------------------------|
| **Parsing** | Regex or string-splitting is fragile; the wording changes every run | Predictable keys and types |
| **Databases / APIs** | Can't insert a paragraph into columns | Fields map directly to columns or request bodies |
| **Agents and tools** | Tools need exact arguments (`city="Paris"`, `days=3`) | Valid arguments the tool can run |
| **Data extraction** | Need name, date, amount from messy text | Typed fields |
| **Validation** | No way to check a sentence is "correct" | Schema checks types, required fields, allowed values |
| **Downstream chains** | Next step needs specific inputs | Clean hand-off between steps |
| **Consistency** | Different format each time | Same shape every time |

Typical use cases:
- Extract invoice fields, resume details or meeting action items
- Classify support tickets (category, priority, sentiment)
- Generate synthetic datasets (see the case study)
- Return tool-call arguments for agents
- Fill a UI form or build a report from text

---

## 3. Ways to get structured output

Two broad situations:

```
                     Structured output
                           │
         ┌─────────────────┴──────────────────┐
         ▼                                    ▼
 Model supports it natively           Model does NOT support it natively
 (OpenAI, Claude, Gemini, ...)        (many open-source models, some HF models)
         │                                    │
         ▼                                    ▼
 llm.with_structured_output(schema)   Prompt + Output Parser
```

| Approach | How it works | When to use |
|----------|--------------|-------------|
| **`with_structured_output()`** | LangChain asks the model to follow a schema (via tool/function calling or JSON mode) and returns a ready-made object | Default choice with modern models |
| **Output parsers** | You add format instructions to the prompt, then parse the text reply | Models without native structured output |
| **Manual JSON prompt + `json.loads`** | Ask for JSON and parse yourself | Quick hacks only (fragile) |

---

## 4. `with_structured_output`

You give the model a **schema** (the shape you want), and it returns data in that shape.

```python
structured_llm = llm.with_structured_output(MySchema)
result = structured_llm.invoke("your prompt")
```

You can define the schema in **three ways**:

| Schema type | Validation | Returns | Best for |
|-------------|-----------|---------|----------|
| **`TypedDict`** | No (type hints only) | `dict` | Simple, lightweight |
| **Pydantic `BaseModel`** | **Yes** (types, constraints) | Pydantic object | Safest, most features |
| **JSON Schema** | Depends | `dict` | Language-independent, no Python classes |

### 4.1 `TypedDict`

```python
from typing import TypedDict, Annotated, Optional

class Review(TypedDict):
    summary: Annotated[str, "A brief summary of the review"]
    sentiment: Annotated[str, "Positive, negative or neutral"]
    rating: Optional[int]

structured_llm = llm.with_structured_output(Review)

text = "The phone's battery lasts two days and the camera is great, but it's pricey."
result = structured_llm.invoke(f"Analyze this review: {text}")

print(result)
# {'summary': 'Great battery and camera but expensive', 'sentiment': 'positive', 'rating': None}
print(type(result))   # <class 'dict'>
```

- `Annotated[type, "description"]` gives the LLM a **hint** about each field.
- **Limitation**: no runtime validation. If the model returns a wrong type, nothing stops it.

### 4.2 Pydantic (recommended)

```python
from pydantic import BaseModel, Field
from typing import Optional, Literal

class Review(BaseModel):
    summary: str = Field(description="A brief summary of the review")
    sentiment: Literal["positive", "negative", "neutral"] = Field(
        description="Overall sentiment"
    )
    rating: Optional[int] = Field(default=None, ge=1, le=5,
                                  description="Rating from 1 to 5, if mentioned")
    pros: list[str] = Field(default_factory=list, description="Positive points")
    cons: list[str] = Field(default_factory=list, description="Negative points")

structured_llm = llm.with_structured_output(Review)
result = structured_llm.invoke(f"Analyze this review: {text}")

print(result.sentiment)     # 'positive'
print(result.pros)          # ['battery lasts two days', 'great camera']
print(result.model_dump())  # convert to dict
```

Why Pydantic is usually the best choice:
- **Validation**: types, ranges (`ge`, `le`), allowed values (`Literal`)
- **Defaults** and optional fields
- **Nested** models and lists
- **Descriptions** guide the model
- Returns a real object with dot access and `.model_dump()` / `.model_dump_json()`

### 4.3 JSON Schema

```python
json_schema = {
    "title": "Review",
    "description": "Analysis of a product review",
    "type": "object",
    "properties": {
        "summary":   {"type": "string", "description": "Brief summary"},
        "sentiment": {"type": "string", "enum": ["positive", "negative", "neutral"]},
        "rating":    {"type": "integer", "minimum": 1, "maximum": 5},
    },
    "required": ["summary", "sentiment"],
}

structured_llm = llm.with_structured_output(json_schema)
print(structured_llm.invoke(f"Analyze this review: {text}"))   # returns a dict
```

Useful when the schema must be shared with non-Python systems.

### 4.4 Lists and nested structures (the Paris itinerary)

```python
class Activity(BaseModel):
    time: Literal["Morning", "Afternoon", "Evening"]
    activity: str

class Itinerary(BaseModel):
    city: str
    activities: list[Activity]

plan = llm.with_structured_output(Itinerary).invoke(
    "Can you create a one-day travel itinerary for Paris?"
)

for a in plan.activities:
    print(f"{a.time}: {a.activity}")
```

### 4.5 The `method` parameter (how the schema is enforced)

```python
llm.with_structured_output(Review, method="json_schema")
```

| Method | Mechanism | Notes |
|--------|-----------|-------|
| `function_calling` | Schema is sent as a tool/function definition | Most widely supported |
| `json_mode` | Model is forced to output valid JSON, and you must describe the shape in the prompt | Guarantees JSON, but not your schema |
| `json_schema` | Provider-level strict schema enforcement | Strongest guarantee where available |

Defaults differ by provider. If the schema isn't followed, try another `method`.

### 4.6 Getting the raw response too

```python
structured_llm = llm.with_structured_output(Review, include_raw=True)
out = structured_llm.invoke(f"Analyze this review: {text}")

out["parsed"]          # your Review object (or None on failure)
out["raw"]             # original AIMessage (token usage, tool calls)
out["parsing_error"]   # exception if parsing failed
```

### 4.7 Using it inside a chain

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "You extract structured information from product reviews."),
    ("human", "{review}"),
])

chain = prompt | llm.with_structured_output(Review)
print(chain.invoke({"review": text}))

# batch many at once
chain.batch([{"review": r} for r in list_of_reviews])
```

### 4.8 Tips

- Write **clear field descriptions**. The model reads them.
- Use `Literal` or `Enum` to limit choices (avoids "Positive" vs "positive" mismatches).
- Mark uncertain fields `Optional` so the model can return `None` instead of guessing.
- Keep `temperature=0` for extraction tasks.
- Handle failures with `try/except` or `.with_retry()`.

---

## 5. Output parsers

If a model **doesn't support** `with_structured_output` (some open-source or Hugging Face models), the approach is:

```
Prompt + format instructions ──► LLM ──► text ──► Output Parser ──► structured object
```

### 5.1 `JsonOutputParser`

```python
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate

parser = JsonOutputParser()

prompt = PromptTemplate(
    template="Give 3 facts about {topic}. Return JSON.\n{format_instructions}",
    input_variables=["topic"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

chain = prompt | llm | parser
print(chain.invoke({"topic": "the Moon"}))     # dict
```

Limitation: it returns JSON but does **not enforce a schema**, so the keys can vary.

### 5.2 `PydanticOutputParser` (schema enforced)

```python
from langchain_core.output_parsers import PydanticOutputParser

class Person(BaseModel):
    name: str = Field(description="Person's name")
    age: int = Field(gt=18, description="Age of the person")
    city: str = Field(description="City they live in")

parser = PydanticOutputParser(pydantic_object=Person)

prompt = PromptTemplate(
    template="Generate a fictional {nationality} person.\n{format_instructions}",
    input_variables=["nationality"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

chain = prompt | llm | parser
print(chain.invoke({"nationality": "Indian"}))
# Person(name='Aarav Sen', age=27, city='Kolkata')
```

`get_format_instructions()` injects text such as "Return a JSON object matching this schema..." into the prompt.

### 5.3 Other parsers

| Parser | Output |
|--------|--------|
| `StrOutputParser` | Plain string (just the content) |
| `JsonOutputParser` | Python dict |
| `PydanticOutputParser` | Validated Pydantic object |
| `StructuredOutputParser` | Dict from response schemas (older style) |
| `CommaSeparatedListOutputParser` | List of strings |

### 5.4 Fixing broken output

```python
from langchain.output_parsers import OutputFixingParser
fixing_parser = OutputFixingParser.from_llm(parser=parser, llm=llm)   # asks the LLM to repair bad output
```

### 5.5 `with_structured_output` vs parsers

| | `with_structured_output` | Output parser |
|---|--------------------------|---------------|
| Reliability | High (uses provider features) | Depends on the model following instructions |
| Setup | One line | Prompt + format instructions + parser |
| Works with all models | No (needs support) | Yes |
| Validation | Yes (Pydantic) | Yes (`PydanticOutputParser`) |
| Recommended for | OpenAI, Claude, Gemini and similar | Models without native structured output |

---

## 6. Case study: dataset generation

**Goal**: use an LLM to generate a **clean, structured dataset** (rows and columns) that you can save as CSV or JSON. This is useful for synthetic training data, testing, demos and prototyping.

Without structure the LLM returns paragraphs. With structured output, **every row has the same fields**.

### 6.1 Define the row schema

Example: a synthetic customer-support dataset.

```python
from pydantic import BaseModel, Field
from typing import Literal

class SupportTicket(BaseModel):
    customer_name: str
    message: str = Field(description="What the customer wrote, 1-3 sentences")
    category: Literal["billing", "technical", "delivery", "account", "other"]
    sentiment: Literal["positive", "neutral", "negative"]
    priority: Literal["low", "medium", "high"]

class TicketDataset(BaseModel):
    tickets: list[SupportTicket]
```

### 6.2 Generate rows

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "You generate realistic synthetic data for an e-commerce company in India."),
    ("human", "Generate {n} diverse customer support tickets. "
              "Cover all categories and a mix of sentiments and priorities."),
])

chain = prompt | llm.with_structured_output(TicketDataset)
dataset = chain.invoke({"n": 10})

print(len(dataset.tickets))
print(dataset.tickets[0])
```

### 6.3 Convert to a DataFrame and save

```python
import pandas as pd

df = pd.DataFrame([t.model_dump() for t in dataset.tickets])
print(df.head())

df.to_csv("support_tickets.csv", index=False)
df.to_json("support_tickets.json", orient="records", indent=2)
```

### 6.4 Generate a larger dataset (batching)

LLMs have output limits, so generate in several calls and combine them. Vary the instructions to avoid duplicates.

```python
topics = ["billing issues", "late deliveries", "app crashes", "login problems", "refund requests"]

inputs = [{"n": 10, "focus": t} for t in topics]

prompt = ChatPromptTemplate.from_messages([
    ("system", "You generate realistic synthetic data for an e-commerce company in India."),
    ("human", "Generate {n} customer support tickets mainly about: {focus}."),
])
chain = prompt | llm.with_structured_output(TicketDataset)

results = chain.batch(inputs)      # parallel calls

rows = [t.model_dump() for r in results for t in r.tickets]
df = pd.DataFrame(rows).drop_duplicates(subset="message")
df.to_csv("support_tickets_large.csv", index=False)
print(df.shape, df["category"].value_counts(), sep="\n")
```

### 6.5 Quality checks for generated data

- **Check class balance** with `df["category"].value_counts()`.
- **Remove duplicates** and near-duplicates.
- **Validate** with Pydantic (already done on each row).
- **Spot-check** a sample by hand for realism and mistakes.
- Use a slightly **higher temperature** (0.7–1.0) for variety, but keep the schema strict.
- Be aware: synthetic data can carry the **model's biases**, so don't treat it as real-world ground truth.

### 6.6 Other dataset ideas

| Dataset | Fields |
|---------|--------|
| Q&A pairs for fine-tuning | `question`, `answer`, `difficulty` |
| Product catalog | `name`, `category`, `price`, `description` |
| Resume samples | `name`, `skills[]`, `experience_years` |
| Classification data | `text`, `label` |
| Chat dialogues | `speaker`, `utterance` |

---

## Cheat sheet

```python
# 1) Pydantic schema (recommended)
class Out(BaseModel):
    field: str = Field(description="...")

structured = llm.with_structured_output(Out)
structured.invoke("prompt")             # returns an Out object

# 2) TypedDict -> dict, no validation
class Out(TypedDict):
    field: Annotated[str, "description"]

# 3) JSON Schema -> dict
llm.with_structured_output(json_schema_dict)

# 4) Options
llm.with_structured_output(Out, method="json_schema", include_raw=True)

# 5) Model without native support
chain = prompt | llm | PydanticOutputParser(pydantic_object=Out)
```

| Choose | When |
|--------|------|
| Pydantic | You need validation, nesting, constraints (default choice) |
| TypedDict | Quick and simple, no validation needed |
| JSON Schema | Cross-language schema sharing |
| Output parser | Model has no native structured output support |

## Practice ideas

1. Make the Paris itinerary return a list of `{time, activity, cost}` and print a table.
2. Extract `name`, `email`, `phone` from a messy email signature.
3. Build a review analyzer (sentiment, pros, cons) and run it over 20 reviews with `.batch()`.
4. Generate a 50-row synthetic dataset and save it as CSV.
5. Run the same Pydantic schema against two providers and compare the outputs.
6. Use `PydanticOutputParser` with a local Ollama model and compare it with `with_structured_output`.

## Resources

- Docs: https://python.langchain.com
- Pydantic: https://docs.pydantic.dev