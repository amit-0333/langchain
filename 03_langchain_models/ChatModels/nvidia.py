from langchain_nvidia_ai_endpoints import ChatNVIDIA
from dotenv import load_dotenv

load_dotenv()

chat = ChatNVIDIA(model="nvidia/nemotron-3.5-lightning-30b-a3b", temperature=0.5)
res = chat.invoke("what is machine learning?")

print(res.content)