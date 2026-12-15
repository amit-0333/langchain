from langchain_community.document_loaders import WebBaseLoader
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()


model = ChatNVIDIA(model='nvidia/nemotron-3.5-super-vl-120b-a12b',temperature=0.5,
    max_completion_tokens=2048,)

prompt = PromptTemplate(
    template='Answer the following question \n {question} from the following text - \n {text}',
    input_variables=['question','text']
)

parser = StrOutputParser()

url = 'https://letsdiscoverthingsthataregood.wordpress.com/2019/09/30/red-dead-redemption-2/'
loader = WebBaseLoader(url)

docs = loader.load()


chain = prompt | model | parser

print(chain.invoke({'question':'Who is the main character in the following text?', 'text':docs[0].page_content}))