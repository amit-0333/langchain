# Document Loaders in LangChain

My learning notes and practice code for **LangChain Document Loaders**: what they are, the main loaders (`TextLoader`, `PyPDFLoader`, `WebBaseLoader`, `CSVLoader`, `DirectoryLoader`), and the difference between `load()` and `lazy_load()`.

---

## Table of Contents

1. [What are Document Loaders?](#1-what-are-document-loaders)
2. [The Document Object](#2-the-document-object)
3. [Plan of Action](#3-plan-of-action)
4. [TextLoader](#4-textloader)
5. [PyPDFLoader](#5-pypdfloader)
6. [WebBaseLoader](#6-webbaseloader)
7. [CSVLoader](#7-csvloader)
8. [DirectoryLoader](#8-directoryloader)
9. [load() vs lazy_load()](#9-load-vs-lazy_load)
10. [Loaders Compared](#10-loaders-compared)
11. [Project Structure](#11-project-structure)
12. [Setup and Installation](#12-setup-and-installation)

---

## 1. What are Document Loaders?

Document loaders are **components in LangChain used to load data from various sources into a standardized format** (usually as `Document` objects), which can then be used for chunking, embeddings, retrieval, and generation.

Data lives in many places (PDFs, text files, databases, S3, web pages), and each source has its own format. A loader reads the source and converts it into **one common format**, so the rest of the pipeline works the same no matter where the data came from.

```mermaid
flowchart LR
    A["PDF"] --> L
    B["TXT"] --> L
    C["Database"] --> L
    D["S3"] --> L
    E["Web page"] --> L
    F["CSV"] --> L
    L{{"Document Loader"}} --> G["Common format:<br/>Document objects"]

    style L fill:#fde68a,stroke:#b45309,color:#000
    style G fill:#bfdbfe,stroke:#1d4ed8,color:#000
```

Document loaders are the **first step of a RAG pipeline**:

```mermaid
flowchart LR
    S1["1. Load<br/>Document Loaders"] --> S2["2. Split<br/>Text Splitter"]
    S2 --> S3["3. Embed<br/>Embeddings"]
    S3 --> S4[("4. Store<br/>Vector DB")]
    S4 --> S5["5. Retrieve<br/>Relevant chunks"]
    S5 --> S6["6. Generate<br/>LLM answer"]

    style S1 fill:#fde68a,stroke:#b45309,color:#000
```

---

## 2. The Document Object

Every loader returns `Document` objects. Each one has two parts:

| Field | Description |
|---|---|
| `page_content` | The actual text content |
| `metadata` | Extra info about the content, such as the source file, page number, or row number |

```python
Document(
    page_content="The actual text content",
    metadata={"source": "filename.pdf", ...}
)
```

```mermaid
classDiagram
    class Document {
        +str page_content
        +dict metadata
    }
    note for Document "page_content = the text<br/>metadata = source, page, row, ..."
```

---

## 3. Plan of Action

**Document Loaders** is the main concept, and it branches into the loaders covered in these notes:

```mermaid
flowchart TD
    DL["Document Loaders<br/>(main concept)"]
    DL --> T["TextLoader"]
    DL --> P["PyPDFLoader"]
    DL --> W["WebBaseLoader"]
    DL --> C["CSVLoader"]
    DL --> D["DirectoryLoader"]

    style DL fill:#fde68a,stroke:#b45309,color:#000
    style T fill:#bbf7d0,stroke:#15803d,color:#000
    style P fill:#bbf7d0,stroke:#15803d,color:#000
    style W fill:#bbf7d0,stroke:#15803d,color:#000
    style C fill:#bbf7d0,stroke:#15803d,color:#000
    style D fill:#bbf7d0,stroke:#15803d,color:#000
```

---

## 4. TextLoader

Loads a plain `.txt` file. It is the simplest loader and returns **one Document for the whole file**.

```mermaid
flowchart LR
    F["sample.txt"] --> TL["TextLoader"] --> R["[ Document ]<br/>1 Document"]
```

### Code

```python
from langchain_community.document_loaders import TextLoader

loader = TextLoader('sample.txt', encoding='utf-8')
docs = loader.load()

print(type(docs))              # <class 'list'>
print(len(docs))               # 1
print(docs[0].page_content)    # full text of the file
print(docs[0].metadata)        # {'source': 'sample.txt'}
```

### Using it in a chain (summarize the loaded text)

```python
from langchain_community.document_loaders import TextLoader
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

model = ChatNVIDIA(
    model='nvidia/nemotron-3.5-super-vl-120b-a12b',
    temperature=0.5,
    max_completion_tokens=2048,
)

prompt = PromptTemplate(
    template='Write a summary for the following text - \n {text}',
    input_variables=['text']
)

parser = StrOutputParser()

loader = TextLoader('sample.txt', encoding='utf-8')
docs = loader.load()

chain = prompt | model | parser
print(chain.invoke({'text': docs[0].page_content}))
```

```mermaid
flowchart LR
    A["TextLoader<br/>docs[0].page_content"] --> B["PromptTemplate"] --> C["ChatNVIDIA model"] --> D["StrOutputParser"] --> E["Summary"]
```

> **Note:** the name inside `{}` in the template, the name in `input_variables`, and the key passed to `invoke()` must all match (here: `text`).

---

## 5. PyPDFLoader

Loads a PDF file using the `pypdf` library. It returns **one Document per page**.

```mermaid
flowchart LR
    F["sample.pdf<br/>3 pages"] --> PL["PyPDFLoader"]
    PL --> D1["Document<br/>page 0"]
    PL --> D2["Document<br/>page 1"]
    PL --> D3["Document<br/>page 2"]
```

### Code

```python
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader('sample.pdf')
docs = loader.load()

print(type(docs))              # <class 'list'>
print(len(docs))               # 3 (one Document per page)
print(docs[0].page_content)    # text of page 1
print(docs[0].metadata)        # {'source': 'sample.pdf', 'page': 0, ...}
```

### Join all pages into one string

```python
full_text = "\n".join(doc.page_content for doc in docs)
```

**Limitations**
- Works best on **text-based PDFs** (where text can be selected and copied).
- **Scanned PDFs** are images, so you need an OCR-based loader.
- Tables and complex layouts may not extract perfectly.

---

## 6. WebBaseLoader

Loads the text content of **web pages** from URLs. It needs `beautifulsoup4` to parse the HTML.

```mermaid
flowchart LR
    U["URL"] --> WL["WebBaseLoader"] --> H["Fetch HTML"] --> BS["BeautifulSoup<br/>parses HTML"] --> DOC["Document<br/>per URL"]
```

### Code

```python
import os
os.environ["USER_AGENT"] = "my-langchain-app"   # removes the USER_AGENT warning

from langchain_community.document_loaders import WebBaseLoader

url = 'https://example.com'
loader = WebBaseLoader(url)
docs = loader.load()

print(len(docs))               # 1 Document per URL
print(docs[0].page_content)    # text from the page
print(docs[0].metadata)        # source, title, language, ...
```

To load several pages, pass a list of URLs: `WebBaseLoader([url1, url2])`.

---

## 7. CSVLoader

Loads a CSV file and returns **one Document per row**. Each row becomes `column: value` lines.

```mermaid
flowchart LR
    F["sample.csv<br/>10 rows"] --> CL["CSVLoader"]
    CL --> R0["Document<br/>row 0"]
    CL --> R1["Document<br/>row 1"]
    CL --> RN["... Document<br/>row 9"]
```

### Sample data (`sample.csv`)

```csv
id,name,department,city,salary
1,Amit Kumar,Engineering,Kolkata,85000
2,Priya Sharma,Data Science,Bengaluru,95000
...
```

### Code

```python
from pathlib import Path
from langchain_community.document_loaders import CSVLoader

file_path = Path(__file__).parent / 'sample.csv'

loader = CSVLoader(file_path=file_path, encoding='utf-8')
docs = loader.load()

print(len(docs))               # 10 (one Document per row)
print(docs[1])                 # second row
print(docs[0].metadata)        # {'source': '...sample.csv', 'row': 0}
```

Example `page_content` for one row:

```
id: 1
name: Amit Kumar
department: Engineering
city: Kolkata
salary: 85000
```

---

## 8. DirectoryLoader

Loads **many files from a folder at once**. You choose which files to match with `glob`, and which loader to use for each file with `loader_cls`.

```mermaid
flowchart TD
    DIR["Folder<br/>(many files)"] --> DLD["DirectoryLoader<br/>glob + loader_cls"]
    DLD --> M1["file1.pdf -> PyPDFLoader"]
    DLD --> M2["file2.pdf -> PyPDFLoader"]
    DLD --> M3["file3.pdf -> PyPDFLoader"]
    M1 --> OUT["List of Documents"]
    M2 --> OUT
    M3 --> OUT
```

### Code

```python
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

loader = DirectoryLoader(
    path='.',                  # folder to scan
    glob='*.pdf',              # which files to load
    loader_cls=PyPDFLoader     # loader used for each file
)

docs = loader.load()
print(len(docs))
```

Use `glob='*.txt'` with `loader_cls=TextLoader` to load text files the same way.

---

## 9. load() vs lazy_load()

Every loader gives you two ways to read data.

| | `load()` | `lazy_load()` |
|---|---|---|
| Type | **Eager loading** (loads everything at once) | **Lazy loading** (loads on demand) |
| Returns | A **list** of `Document` objects | A **generator** of `Document` objects |
| Memory | Loads all documents immediately into memory | Documents are fetched one at a time as needed |
| Best when | The number of documents is small, and you want everything loaded upfront | You deal with large documents or lots of files, and want to stream processing (chunking, embedding) without using lots of memory |

```mermaid
flowchart TB
    subgraph EAGER["load() - eager"]
        direction LR
        E1["Source"] --> E2["Load ALL documents"] --> E3["List in memory<br/>[doc1, doc2, doc3, ...]"]
    end
    subgraph LAZY["lazy_load() - lazy"]
        direction LR
        L1["Source"] --> L2["Generator"]
        L2 -->|"next"| L3["doc1 -> process"]
        L2 -->|"next"| L4["doc2 -> process"]
        L2 -->|"next"| L5["doc3 -> process"]
    end
```

### Code

```python
# Eager: everything in memory at once
docs = loader.load()
print(len(docs))

# Lazy: one document at a time
for doc in loader.lazy_load():
    print(doc.metadata)        # process each doc, then move on
```

**Rule of thumb:** small data, use `load()`. Big data, use `lazy_load()`.

---

## 10. Loaders Compared

| Loader | Source | Documents returned | Extra install | Typical metadata |
|---|---|---|---|---|
| `TextLoader` | `.txt` file | 1 per file | None | `source` |
| `PyPDFLoader` | `.pdf` file | 1 per page | `pypdf` | `source`, `page` |
| `WebBaseLoader` | Web page URL | 1 per URL | `beautifulsoup4` | `source`, `title`, `language` |
| `CSVLoader` | `.csv` file | 1 per row | None | `source`, `row` |
| `DirectoryLoader` | Folder of files | Depends on `loader_cls` | Depends on `loader_cls` | Depends on `loader_cls` |

---

## 11. Project Structure

```
09_document_loaders/
├── text_loader.py
├── pdf_loader.py
├── webbase_loader.py
├── csv_loader.py
├── directory_loader.py
├── sample.txt
├── sample.pdf
└── sample.csv
```

---

## 12. Setup and Installation

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows

# 2. Install the packages
pip install langchain-community
pip install pypdf beautifulsoup4
pip install langchain-nvidia-ai-endpoints python-dotenv
```

| Package | Needed for |
|---|---|
| `langchain-community` | All the loaders |
| `pypdf` | `PyPDFLoader` |
| `beautifulsoup4` | `WebBaseLoader` |
| `langchain-nvidia-ai-endpoints` | `ChatNVIDIA` model |
| `python-dotenv` | Reading the `.env` file |

Create a `.env` file:

```
NVIDIA_API_KEY=nvapi-xxxxxxxx
USER_AGENT=my-langchain-app
```

Run any script from inside the folder:

```bash
cd 09_document_loaders
python text_loader.py
```

---

## Key Takeaways

- Loaders convert **any source** into **`Document` objects** (`page_content` + `metadata`).
- Different loaders split data differently: **file** (`TextLoader`), **page** (`PyPDFLoader`), **row** (`CSVLoader`), **URL** (`WebBaseLoader`).
- `DirectoryLoader` loads many files at once using `glob` and `loader_cls`.
- `load()` returns a **list** (eager); `lazy_load()` returns a **generator** (memory friendly).
- Loading is the **first step of RAG**, followed by splitting, embedding, storing, retrieving, and generating.