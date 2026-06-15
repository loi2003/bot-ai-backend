from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# 1. Đọc dữ liệu từ file txt
loader = TextLoader("bank_data.txt", encoding="utf-8")
documents = loader.load()

# 2. Băm nhỏ văn bản
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = text_splitter.split_documents(documents)

# 3. Dùng mô hình nhúng (Embedding) tiếng Việt nội bộ
embedding_model = HuggingFaceEmbeddings(model_name="keepitreal/vietnamese-sbert")

# 4. Lưu thành Vector Database trên ổ cứng của bạn (Thư mục chroma_db)
vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="./chroma_db"
)
print("✅ Đã tạo Local Vector DB thành công! Hãy chạy file Backend.")