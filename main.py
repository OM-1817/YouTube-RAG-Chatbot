from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from vectors import create_retriever,prompt

model=OllamaLLM(model="llama3.2")

video_id = input("Enter YouTube Video ID: ")
retriever = create_retriever(video_id)

def format_docs(retrieved_docs):
    context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
    return context_text

parellal_chain=RunnableParallel({
    'context': retriever | RunnableLambda(format_docs),
    'question': RunnablePassthrough(),
    }
)

parser=StrOutputParser()

chain=parellal_chain | prompt | model | parser

while True:
    question=input("ask a question (q to quit): ")
    if question=='q':
        break
    
    result=chain.invoke(question)
    print(result)