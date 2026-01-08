from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

model = OllamaLLM(model="llama3.2")

template = """
You are an exeprt in answering questions about a pizza restaurant

Here are some relevant reviews: {reviews}

Here is the question to answer: {question}
"""
prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model #compose these components into a chain

print("-------------------------------\n")
print("Ask your question (q to quit)")
while True:
    question = input("your response : ")
    print("\n-------------------------------\n")
    if question == "q":
        break

    result = chain.invoke({'reviews':[], "question":question})
    print(result,'\n')

# while True:
#     print("\n\n-------------------------------")
#     question = input("Ask your question (q to quit): ")
#     print("\n\n")
#     if question == "q":
#         break
    
#     reviews = retriever.invoke(question)
#     result = chain.invoke({"reviews": reviews, "question": question}) #Run this chain / model / prompt one time with the given input and return the result.