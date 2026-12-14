from langchain_nvidia_ai_endpoints import ChatNVIDIA
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

prompt = PromptTemplate(
    template='Generate 5 interesting facts about {topic}',
    input_variables=['topic']
)

model = ChatNVIDIA(model="nvidia/nemotron-3.5-lightning-30b-a3b", temperature=0.5,max_completion_tokens=2048)

parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke({'topic':'nitya'})

print(result)

chain.get_graph().print_ascii()