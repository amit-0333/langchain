from langchain_community.retrievers import WikipediaRetriever

retriever = WikipediaRetriever(top_k_results=2, lang="en")

docs = retriever.invoke("Indian Premier League")

for i, doc in enumerate(docs, 1):
    print(f"\n--- Result {i}: {doc.metadata['title']} ---")
    print(doc.page_content[:500])