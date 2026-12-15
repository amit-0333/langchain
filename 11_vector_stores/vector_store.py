# Chroma + LangChain: simple demo
# Needs OPENAI_API_KEY in a .env file

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

load_dotenv()


# Step 1: Create documents
doc1 = Document(
    page_content="Virat Kohli is one of the most successful and consistent batsmen in IPL history. "
                 "Known for his aggressive batting style and fitness.",
    metadata={"team": "Royal Challengers Bangalore"},
)
doc2 = Document(
    page_content="Rohit Sharma is the most successful captain in IPL history, leading Mumbai Indians "
                 "to five titles. He is known for his calm captaincy.",
    metadata={"team": "Mumbai Indians"},
)
doc3 = Document(
    page_content="MS Dhoni, famously known as Captain Cool, has led Chennai Super Kings to multiple "
                 "IPL titles. His finishing skills and wicketkeeping are legendary.",
    metadata={"team": "Chennai Super Kings"},
)
doc4 = Document(
    page_content="Jasprit Bumrah is considered one of the best fast bowlers in T20 cricket. "
                 "Playing for Mumbai Indians, he is known for his yorkers and death bowling.",
    metadata={"team": "Mumbai Indians"},
)
doc5 = Document(
    page_content="Ravindra Jadeja is a dynamic all-rounder who contributes with both bat and ball. "
                 "Representing Chennai Super Kings, his fielding is exceptional.",
    metadata={"team": "Chennai Super Kings"},
)

docs = [doc1, doc2, doc3, doc4, doc5]


# Step 2: Create the vector store
vector_store = Chroma(
    embedding_function=OpenAIEmbeddings(),
    persist_directory="my_chroma_db",   # save folder
    collection_name="sample",           # table name
)


# Step 3: Add documents
ids = ["1", "2", "3", "4", "5"]         # our own ids
vector_store.add_documents(docs, ids=ids)
print("Step 3: added", len(ids), "documents")


# Step 4: View stored data
data = vector_store.get(include=["documents", "metadatas"])
print("\nStep 4: stored documents")
for i, text, meta in zip(data["ids"], data["documents"], data["metadatas"]):
    print(f"  id={i} | {meta['team']} | {text[:50]}...")


# Step 5: Similarity search
print("\nStep 5: similarity search -> 'Who among these is a bowler?'")
results = vector_store.similarity_search("Who among these is a bowler?", k=2)
for r in results:
    print("  ", r.page_content[:60], "|", r.metadata)


# Step 6: Search with score (lower = more similar)
print("\nStep 6: with scores")
for doc, score in vector_store.similarity_search_with_score("Who among these is a bowler?", k=2):
    print(f"   score={score:.3f} | {doc.page_content[:50]}...")


# Step 7: Filter by metadata
print("\nStep 7: only Chennai Super Kings")
results = vector_store.similarity_search(
    "Who is a great player?", k=3, filter={"team": "Chennai Super Kings"}
)
for r in results:
    print("  ", r.page_content[:60], "|", r.metadata)


# Step 8: Update a document
updated_doc1 = Document(
    page_content="Virat Kohli, former RCB captain, is one of the greatest run-scorers in IPL history.",
    metadata={"team": "Royal Challengers Bangalore"},
)
vector_store.update_document(document_id="1", document=updated_doc1)
print("\nStep 8: updated ->", vector_store.get(ids=["1"])["documents"][0])


# Step 9: Delete a document
vector_store.delete(ids=["5"])
print("\nStep 9: documents left ->", len(vector_store.get()["ids"]))


# Step 10: Use as a retriever
retriever = vector_store.as_retriever(search_kwargs={"k": 2})
print("\nStep 10: retriever ->", retriever.invoke("Tell me about captaincy")[0].page_content[:60])