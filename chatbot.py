import os
import pandas as pd

# ✅ Recommended imports
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain.docstore.document import Document

# 🔑 Your API key (⚠️ keep private in production)
groq_api_key = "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"

# ✅ Load your dataset
csv_file = "data/simulated_medical_store_data_updated.csv"  # adjust if needed
df = pd.read_csv(csv_file)

# ✅ Show available columns
print("📊 Columns in dataset:", df.columns.tolist())

# ✅ Convert rows into documents for vector search
documents = []
for _, row in df.iterrows():
    text = f"Product: {row.get('product_name', 'N/A')}, "
    text += f"Category: {row.get('category', 'N/A')}, "
    text += f"Quantity: {row.get('quantity', 0)}, "
    text += f"Total Sale: {row.get('total_sale', 0)}, "
    text += f"Stock Remaining: {row.get('stock_remaining', 0)}, "
    text += f"Date: {row.get('date', 'N/A')}"
    documents.append(Document(page_content=text))

# ✅ Create embeddings + FAISS vectorstore
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(documents, embeddings)

# ✅ Load Groq LLM (use supported model)
llm = ChatGroq(api_key=groq_api_key, model="llama-3.3-70b-versatile")

# ✅ Retrieval-based QA system
qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(),
    chain_type="stuff"
)

# ✅ Interactive chatbot loop
print("\n🤖 Business Assistant AI is ready! Ask me anything about your sales data. (type 'exit' to quit)\n")

while True:
    query = input("You: ")
    if query.lower() in ["exit", "quit"]:
        print("👋 Goodbye! Have a productive day!")
        break

    try:
        response = qa.run(query)
        print("AI:", response, "\n")
    except Exception as e:
        print("⚠️ Error:", str(e), "\n")













