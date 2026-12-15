from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader('sample.pdf')

docs = loader.load()

splitter = CharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=0,
    separator=''
)

result = splitter.split_documents(docs)

print(result[1].page_content)



# from langchain_text_splitters import CharacterTextSplitter

# text = """Text splitting is the process of breaking large text into smaller chunks
# that an LLM can handle effectively. Many models have maximum input size limits,
# so splitting lets us process long documents."""

# splitter = CharacterTextSplitter(
#     separator="",       # split purely by length
#     chunk_size=100,
#     chunk_overlap=10,
# )

# chunks = splitter.split_text(text)

# for i, chunk in enumerate(chunks, 1):
#     print(f"Chunk {i} ({len(chunk)} chars): {chunk}\n")