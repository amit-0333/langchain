import streamlit as st
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_core.prompts import PromptTemplate,load_prompt
from dotenv import load_dotenv

load_dotenv()

st.header("Research Tool")

paper_input = st.selectbox(
    "Select Research Paper Name",
    ["Attention Is All You Need", "BERT: Pre-training of Deep Bidirectional Transformers",
     "GPT-3: Language Models are Few-Shot Learners", "Diffusion Models Beat GANs on Image Synthesis"],
)
style_input = st.selectbox(
    "Select Explanation Style",
    ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"],
)
length_input = st.selectbox(
    "Select Explanation Length",
    ["Short (1-2 paragraphs)", "Medium (3-5 paragraphs)", "Long (detailed explanation)"],
)

# template = PromptTemplate(
#     template="""Please summarize the research paper titled "{paper_input}" with the following specifications:
# Explanation Style: {style_input}
# Explanation Length: {length_input}
# 1. Mathematical Details:
#    - Include relevant mathematical equations if present in the paper.
#    - Explain the mathematical concepts using simple, intuitive code snippets where applicable.
# 2. Analogies:
#    - Use relatable analogies to simplify complex ideas.
# If certain information is not available in the paper, respond with: "Insufficient information available" instead of guessing.
# Ensure the summary is clear, accurate, and aligned with the provided style and length.""",
#     input_variables=["paper_input", "style_input", "length_input"],
#     validate_template=True
# )

chat = ChatNVIDIA(model="nvidia/nemotron-3.5-lightning-30b-a3b", temperature=0.5,max_completion_tokens=2048,timeout=60,)

template = load_prompt('template.json')
prompt = template.format(
        paper_input=paper_input,
        style_input=style_input,
        length_input=length_input,
    )

if st.button("Summarize"):
    
    with st.spinner("Thinking..."):
        res = chat.invoke(prompt)
    st.write(res.content)