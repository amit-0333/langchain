from langchain_nvidia_ai_endpoints import ChatNVIDIA
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Optional, Literal

load_dotenv()

model =  ChatNVIDIA(model="nvidia/nemotron-3.5-lightning-30b-a3b", temperature=0.5)

# schema
class Review(TypedDict):

    key_themes: Annotated[list[str], "Write down all the key themes discussed in the review in a list"]
    summary: Annotated[str, "A brief summary of the review"]
    sentiment: Annotated[Literal["pos", "neg"], "Return sentiment of the review either negative, positive or neutral"]
    pros: Annotated[Optional[list[str]], "Write down all the pros inside a list"]
    cons: Annotated[Optional[list[str]], "Write down all the cons inside a list"]
    name: Annotated[Optional[str], "Write the name of the reviewer"]
    

structured_model = model.with_structured_output(Review)

result = structured_model.invoke("""I recently upgraded to the Samsung Galaxy S24 Ultra, and I must say, it’s an absolute powerhouse! The Snapdragon 8 Gen 3 processor makes everything lightning fast—whether I’m gaming, multitasking, or editing photos. The 5000mAh battery easily lasts a full day even with heavy use, and the 45W fast charging is a lifesaver.

The S-Pen integration is a great touch for note-taking and quick sketches, though I don't use it often. What really blew me away is the 200MP camera—the night mode is stunning, capturing crisp, vibrant images even in low light. Zooming up to 100x actually works well for distant objects, but anything beyond 30x loses quality.

However, the weight and size make it a bit uncomfortable for one-handed use. Also, Samsung’s One UI still comes with bloatware—why do I need five different Samsung apps for things Google already provides? The $1,300 price tag is also a hard pill to swallow.

Pros:
Insanely powerful processor (great for gaming and productivity)
Stunning 200MP camera with incredible zoom capabilities
Long battery life with fast charging
S-Pen support is unique and useful
                                 
Review by Ankit Singh
""")

print(result)

# from langchain_nvidia_ai_endpoints import ChatNVIDIA
# from dotenv import load_dotenv

# load_dotenv()  # needs NVIDIA_API_KEY in your .env file

# model = ChatNVIDIA(model="nvidia/nemotron-3.5-lightning-30b-a3b", temperature=0.5)

# schema = {
#     "title": "Review",
#     "description": "Structured analysis of a product review",
#     "type": "object",
#     "properties": {
#         "key_themes": {
#             "type": "array",
#             "items": {"type": "string"},
#             "description": "All the key themes discussed in the review",
#         },
#         "summary": {
#             "type": "string",
#             "description": "A brief summary of the review",
#         },
#         "sentiment": {
#             "type": "string",
#             "enum": ["positive", "negative", "neutral"],
#             "description": "Overall sentiment of the review",
#         },
#         "pros": {
#             "type": "array",
#             "items": {"type": "string"},
#             "description": "All the pros mentioned in the review",
#         },
#         "cons": {
#             "type": "array",
#             "items": {"type": "string"},
#             "description": "All the cons mentioned in the review",
#         },
#         "name": {
#             "type": "string",
#             "description": "Name of the reviewer",
#         },
#     },
#     # pros, cons and name are optional, so they are left out of "required"
#     "required": ["key_themes", "summary", "sentiment"],
# }

# structured_model = model.with_structured_output(schema)

# review_text = """I recently upgraded to the Samsung Galaxy S24 Ultra, and I must say, it's an absolute powerhouse! The Snapdragon 8 Gen 3 processor makes everything lightning fast—whether I'm gaming, multitasking, or editing photos. The 5000mAh battery easily lasts a full day even with heavy use, and the 45W fast charging is a lifesaver.

# The S-Pen integration is a great touch for note-taking and quick sketches, though I don't use it often. What really blew me away is the 200MP camera—the night mode is stunning, capturing crisp, vibrant images even in low light. Zooming up to 100x actually works well for distant objects, but anything beyond 30x loses quality.

# However, the weight and size make it a bit uncomfortable for one-handed use. Also, Samsung's One UI still comes with bloatware—why do I need five different Samsung apps for things Google already provides? The $1,300 price tag is also a hard pill to swallow.

# Pros:
# Insanely powerful processor (great for gaming and productivity)
# Stunning 200MP camera with incredible zoom capabilities
# Long battery life with fast charging
# S-Pen support is unique and useful

# Review by Ankit Singh
# """

# result = structured_model.invoke(review_text)

# print(result)
# print(result["summary"])
# print(result.get("pros"))  # use .get() for optional fields, they may be missing