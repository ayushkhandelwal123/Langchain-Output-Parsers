from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate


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

template1 = prompt1.invoke({'topic':'black hole'})

result1 = model.invoke(template1)

template2 = prompt2.invoke({'text': result1.content})

result2 = model.invoke(template2)

print(result2.content)
