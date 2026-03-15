from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


# Load environment variables from .env file
load_dotenv()

# Initialize the HuggingFaceEndpoint with the specified model and parameters
llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation"
)
model = ChatHuggingFace(llm=llm)

prompt1 = PromptTemplate(
    template="Write a detailed report on {topic}?",
    input_variables=["topic"]
)

prompt2 = PromptTemplate(
    template="Write a 5 line summary on the following text: {text}",
    input_variables=["text"]
)

parser = StrOutputParser()

chains = prompt1 | model | parser | prompt2 | model | 

result = chains.invoke({'topic':'black hole'})

print(result)
