from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

documents = [
    Document(page_content="Python is a popular language for machine learning."),
    Document(page_content="Python is widely used to build machine learning models."),
    Document(page_content="Many data scientists prefer Python for machine learning."),
    Document(page_content="Python has libraries like scikit-learn and PyTorch."),
    Document(page_content="Python is also used for web development with Django."),
    Document(page_content="Python code is easy to read and beginner friendly."),
]

vector_store = Chroma.from_documents(
    documents, OpenAIEmbeddings(model="text-embedding-3-small")
)

retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 3, "fetch_k": 6, "lambda_mult": 0.5},
)

for i, doc in enumerate(retriever.invoke("Why use Python for machine learning?"), 1):
    print(i, doc.page_content)