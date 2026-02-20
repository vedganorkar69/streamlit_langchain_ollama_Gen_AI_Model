# Import Required Libraries
import os
import streamlit as st

# Import Ollama LLM from LangChain community package
from langchain_community.llms import Ollama

# Import Prompt Template to structure input
from langchain_core.prompts import ChatPromptTemplate

# Import Outer Parser to convert model output into string
from langchain_core.output_parsers import StrOutputParser

# Step 1: Create Prompt Template
# This defines how the AI should behave and what it should do

prompt = ChatPromptTemplate.from_messages(
    [
        # System message defines AI behaviour
        ("system", "You are a helpful assistant. Please respond clearly to the question asked"),
        # User message
        ("user", "Question: {question}"),
    ]
)

# Step 2: Streamlit UI/UX

# App Title
st.title("LangChain Demo with Gemma Model(Ollama)")

# Text input box for user question
input_text = st.text_input("What Question Do You Have In Mind?")


# Step 3: Load Ollama Model
# Load Local Gemma Model (must be pulled using Ollama)

llm = Ollama(model="gemma2:2b")

# Convert model output to string

output_parser = StrOutputParser()

# Create LangChain pipeline (Prompt -> Model -> Output Parser)

chain = prompt | llm | output_parser

# Step 4: Run Model When User Input Question

if input_text:
    respond = chain.invoke({"question": input_text})
    st.write(respond)