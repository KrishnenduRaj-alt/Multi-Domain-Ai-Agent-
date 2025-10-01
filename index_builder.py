import os
from langchain_community.document_loaders import CSVLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# Step 1: Find the first CSV file in the data folder
data_folder = "data"
csv_files = [f for f in os.listdir(data_folder) if f.endswith(".csv")]

if not csv_files:
    raise FileNotFoundError("No CSV files found in the 'data' folder!")

csv_path = os.path.join(data_folder, csv_files[0])
print(f"📄 Loading data from: {csv_path}")

# Step 2: Load CSV into documents
loader = CSVLoader(file_path=csv_path, encoding="utf-8")
documents = loader.load()
print(f"✅ Loaded {len(documents)} rows from CSV")

# Step 3: Create embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Step 4: Create FAISS vector store
vectorstore = FAISS.from_documents(documents, embeddings)

# Step 5: Save the vector store for chatbot use
vectorstore.save_local("faiss_index")
print("💾 FAISS index saved as 'faiss_index'")

