from langchain_nvidia_ai_endpoints import ChatNVIDIA
from dotenv import load_dotenv

load_dotenv()

for m in ChatNVIDIA.get_available_models():
    print(m.id)