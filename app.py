from langchain_perplexity import ChatPerplexity
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser     #default parser as well

import os
from dotenv import load_dotenv

import streamlit as st

load_dotenv()
os.environ["API_KEY"] = os.getenv("API_KEY")


# Prompt Template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a teacher who explains topics using examples."),
    ("human", "{user_input}")
])
# LLM model
llm_model = ChatPerplexity(model="sonar",
                           api_key=os.getenv("API_KEY"))

# Output Parser
output_parser = StrOutputParser()

# Chain - workflow
chain = prompt | llm_model | output_parser   #LCEL composition: prompt → LLM → parser.


# Streamlit app interface
st.title("LangChain demo with Perplexity")

text_input = st.text_input("search a topic for under 50 words")

if text_input:         #"only run when the user has entered some value"
    # Run the chain
    response = chain.invoke({"user_input": text_input})

    # Show LLM response
    st.subheader("Response:")
    st.write(response)
