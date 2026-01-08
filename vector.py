from langchain_ollama import OllamaEmbeddings #Converts text into numerical vector
from langchain_chroma import Chroma #A vector database used to store and search embeddings.
from langchain_core.documents import Document
import os #Used to check if a directory already exists.
import pandas as pd

df = pd.read_csv("realistic_restaurant_reviews.csv")
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

db_location = "./chrome_langchain_db"
add_documents = not os.path.exists(db_location)

if add_documents:
    documents = []
    ids = []
    
    for i, row in df.iterrows():
        document = Document(
            page_content=row["Title"] + " " + row["Review"],
            metadata={"rating": row["Rating"], "date": row["Date"]},
            id=str(i)
        )
        ids.append(str(i))
        documents.append(document)

#create database and location for storing and searching
vector_store = Chroma(
    collection_name="restaurant_reviews",
    persist_directory=db_location, #location to store database
    embedding_function=embeddings #Converts text into numerical vector
)

if add_documents:
    vector_store.add_documents(documents=documents, ids=ids)
    
retriever = vector_store.as_retriever(
    search_kwargs={"k": 5}
)