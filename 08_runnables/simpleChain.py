import random


# Class 1: the (fake) LLM
class FakeLLM:

    def __init__(self):
        print("LLM created")

    def predict(self, prompt):
        response_list = [
            "Delhi is the capital of India",
            "IPL is a cricket league",
            "AI stands for Artificial Intelligence",
        ]
        return {"response": random.choice(response_list)}


# Class 2: the prompt template
class SimplePromptTemplate:

    def __init__(self, template, input_variables):
        self.template = template
        self.input_variables = input_variables

    def format(self, input_dict):
        return self.template.format(**input_dict)


# Class 3: the chain that merges the two classes above
class SimpleLLMChain:

    def __init__(self, llm, prompt):
        self.llm = llm
        self.prompt = prompt

    def run(self, input_dict):
        final_prompt = self.prompt.format(input_dict)
        result = self.llm.predict(final_prompt)
        return result["response"]


# Use it
template = SimplePromptTemplate(
    template="Tell me a {length} fact about {topic}",
    input_variables=["length", "topic"],
)

llm = FakeLLM()

chain = SimpleLLMChain(llm, template)

print(chain.run({"length": "short", "topic": "India"}))