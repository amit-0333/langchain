from langchain_chroma import Chroma
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

documents = [
    Document(page_content="The Grand Canyon is a famous site. Photosynthesis is how plants convert light into energy. Many tourists visit every year."),
    Document(page_content="Football is popular worldwide. Photosynthesis takes place in the chloroplasts. A match lasts 90 minutes."),
    Document(page_content="Paris is known for its art. Plants release oxygen during photosynthesis. The city has many cafes."),
    Document(page_content="Computers process data quickly. Chlorophyll absorbs light for photosynthesis. Laptops are portable."),
    Document(page_content="The Moon orbits the Earth. Photosynthesis uses carbon dioxide and water. Tides are linked to the Moon."),
]

vector_store = Chroma.from_documents(
    documents, OpenAIEmbeddings(model="text-embedding-3-small")
)

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

retriever = ContextualCompressionRetriever(
    base_compressor=LLMChainExtractor.from_llm(llm),
    base_retriever=vector_store.as_retriever(search_kwargs={"k": 4}),
)

for i, doc in enumerate(retriever.invoke("What is photosynthesis?"), 1):
    print(i, doc.page_content)