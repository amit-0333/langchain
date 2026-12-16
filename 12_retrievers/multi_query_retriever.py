from langchain_chroma import Chroma
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

documents = [
    Document(page_content="Eating vegetables and fruits keeps your body healthy."),
    Document(page_content="A balanced diet with protein and fibre supports health."),
    Document(page_content="Exercising 30 minutes a day improves fitness."),
    Document(page_content="Regular walking keeps your heart healthy."),
    Document(page_content="Sleeping 7 to 9 hours helps adults recover."),
    Document(page_content="Meditation and deep breathing help manage stress."),
]

vector_store = Chroma.from_documents(
    documents, OpenAIEmbeddings(model="text-embedding-3-small")
)

retriever = MultiQueryRetriever.from_llm(
    retriever=vector_store.as_retriever(search_kwargs={"k": 2}),
    llm=ChatOpenAI(model="gpt-4o-mini", temperature=0),
)

for i, doc in enumerate(retriever.invoke("How can I stay healthy?"), 1):
    print(i, doc.page_content)