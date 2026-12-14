import random
from abc import ABC, abstractmethod


# The common interface: every class MUST implement invoke
class Runnable(ABC):

    @abstractmethod
    def invoke(self, input_data):
        pass


# Class 1: the (fake) LLM
class FakeLLM(Runnable):

    def __init__(self):
        print("LLM created")

    def invoke(self, prompt):
        response_list = [
            "Delhi is the capital of India",
            "IPL is a cricket league",
            "AI stands for Artificial Intelligence",
        ]
        return {"response": random.choice(response_list)}


# Class 2: the prompt template
class SimplePromptTemplate(Runnable):

    def __init__(self, template, input_variables):
        self.template = template
        self.input_variables = input_variables

    def invoke(self, input_dict):
        return self.template.format(**input_dict)


# Class 3: the chain (also a Runnable, so it has invoke too)
class SimpleLLMChain(Runnable):

    def __init__(self, llm, prompt):
        self.llm = llm
        self.prompt = prompt

    def invoke(self, input_dict):
        final_prompt = self.prompt.invoke(input_dict)
        result = self.llm.invoke(final_prompt)
        return result["response"]


# Class 4: the connector. It joins any list of Runnables into one pipeline
class RunnableConnector(Runnable):

    def __init__(self, runnable_list):
        self.runnable_list = runnable_list

    def invoke(self, input_data):

        for runnable in self.runnable_list:
            input_data = runnable.invoke(input_data)   # output becomes next input

        return input_data


# Use it: every class now has the same method, invoke
template = SimplePromptTemplate(
    template="Tell me a {length} fact about {topic}",
    input_variables=["length", "topic"],
)
llm = FakeLLM()

print(template.invoke({"length": "short", "topic": "India"}))   # prompt text
print(llm.invoke("any prompt"))                                  # {'response': ...}

chain = SimpleLLMChain(llm, template)
print(chain.invoke({"length": "short", "topic": "India"}))      # final answer


# Connect the steps: prompt -> llm
connector_chain = RunnableConnector([template, llm])
print(connector_chain.invoke({"length": "short", "topic": "India"}))   # {'response': ...}


# Why abstract? The rules are enforced.
try:
    Runnable()                      # cannot create the abstract class itself
except TypeError as e:
    print("\nError 1:", e)


class BrokenStep(Runnable):         # forgot to write invoke
    pass


try:
    BrokenStep()
except TypeError as e:
    print("Error 2:", e)