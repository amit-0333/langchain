from langchain_nvidia_ai_endpoints import ChatNVIDIA
from dotenv import load_dotenv

load_dotenv()

llm = ChatNVIDIA(model="nvidia/nemotron-3.5-lightning-30b-a3b", temperature=0.7)


res = llm.invoke("Explain what an embedding is in one sentence.")

print(res.content)

