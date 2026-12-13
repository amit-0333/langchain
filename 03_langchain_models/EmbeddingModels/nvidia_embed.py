from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from dotenv import load_dotenv

load_dotenv()

embeddings = NVIDIAEmbeddings(model="nvidia/nemotron-3-embed-1b")

res = embeddings.embed_query("Explain what an embedding is in one sentence.")

print(len(res))
print(res[:5])