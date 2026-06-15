# from fastapi import FastAPI
# from fastapi.middleware.cors import CORSMiddleware
# from pydantic import BaseModel
# from openai import AsyncOpenAI
# import os
# from dotenv import load_dotenv

# # Tải các biến môi trường từ file .env (OPENAI_API_KEY)
# load_dotenv()

# app = FastAPI(title="Bank Bot API")

# # Cấu hình CORS cho Frontend kết nối
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# # Khởi tạo client OpenAI (Dùng Async để không làm treo server)
# client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# # Cấu trúc dữ liệu nhận từ Frontend (Giờ có thêm session_id để nhận diện ai đang chat)
# class ChatRequest(BaseModel):
#     session_id: str
#     message: str

# # BỘ NHỚ TẠM THỜI (Trong Giai đoạn 1 sẽ lưu vào RAM của server)
# # Cấu trúc: { "session_id_1":[{"role": "user", "content": "..."}, ...], "session_id_2": [...] }
# chat_sessions = {}

# # CÂU LỆNH ĐỊNH HÌNH TÍNH CÁCH (System Prompt)
# SYSTEM_PROMPT = {
#     "role": "system",
#     "content": (
#         "Bạn là trợ lý ảo cao cấp của Ngân hàng. "
#         "Giọng điệu của bạn phải lịch sự, chuyên nghiệp, luôn xưng 'Dạ', 'Thưa' và gọi khách hàng là 'Anh/Chị'. "
#         "Tuyệt đối không trả lời các câu hỏi về chính trị, tôn giáo, hoặc lập trình. Chỉ trả lời các vấn đề tài chính. "
#         "Nếu khách hàng dùng tiếng Anh, hãy trả lời bằng tiếng Anh nhưng vẫn giữ thái độ lịch sự chuẩn mực."
#     )
# }

# @app.post("/api/chat")
# async def chat(request: ChatRequest):
#     session_id = request.session_id
#     user_msg = request.message

#     # 1. Nếu user này mới vào, tạo lịch sử chat mới cho họ (Bắt đầu bằng System Prompt)
#     if session_id not in chat_sessions:
#         chat_sessions[session_id] = [SYSTEM_PROMPT]

#     # 2. Thêm câu hỏi mới của khách vào lịch sử chat
#     chat_sessions[session_id].append({"role": "user", "content": user_msg})

#     try:
#         # 3. Gửi toàn bộ lịch sử (Tối đa 10 câu gần nhất để tiết kiệm tiền) lên OpenAI
#         # Cắt bớt lịch sử giữ lại System Prompt (index 0) và 5 câu gần nhất
#         messages_to_send =[chat_sessions[session_id][0]] + chat_sessions[session_id][-5:]

#         response = await client.chat.completions.create(
#             model="gpt-4o-mini", # Dùng bản mini cho rẻ, cực nhanh mà vẫn thông minh
#             messages=messages_to_send,
#             temperature=0.7 # Độ sáng tạo từ 0 - 1. (0.7 là chuẩn cho ngân hàng: Tự nhiên nhưng không bịaa chuyện)
#         )

#         # 4. Lấy câu trả lời của AI
#         bot_reply = response.choices[0].message.content

#         # 5. Lưu câu trả lời của AI vào bộ nhớ để lần sau nó nhớ
#         chat_sessions[session_id].append({"role": "assistant", "content": bot_reply})

#         return {"reply": bot_reply}

#     except Exception as e:
#         print(f"Lỗi gọi OpenAI: {e}")
#         # Lỡ lỗi mạng hoặc hết tiền API
#         return {"reply": "Dạ, hệ thống đang bận một chút, anh/chị thử lại sau giây lát nhé ạ."}
# Cài đặt: pip install fastapi uvicorn pydantic langchain langchain-community chromadb sentence-transformers
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_community.llms import Ollama
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from fastapi.responses import Response
import os

app = FastAPI(title="Local Bank Bot API")

# Cấu hình CORS cho Frontend kết nối
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost"],  # Chỉ định rõ origin
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
    max_age=600,  # Cache preflight request trong 10 phút
)
@app.options("/api/chat")
async def preflight():
    return Response(status_code=200)
# 1. Khởi tạo LLM cục bộ (Ollama) thay cho OpenAI
# Đảm bảo bạn đã mở terminal và gõ: ollama run qwen2.5
# Đổi sang tên model bạn vừa đúc. Xóa temperature đi vì trong Modelfile đã set là 0.2 rồi
llm = Ollama(model="BankBotAI")

# 2. Kết nối tới Vector DB đã lưu ở Bước 1
embedding_model = HuggingFaceEmbeddings(model_name="keepitreal/vietnamese-sbert")
if os.path.exists("./chroma_db"):
    vector_db = Chroma(persist_directory="./chroma_db", embedding_function=embedding_model)
    retriever = vector_db.as_retriever(search_kwargs={"k": 2}) # Tìm 2 đoạn văn bản khớp nhất
else:
    print("⚠️ CẢNH BÁO: Chưa tìm thấy thư mục chroma_db. Hãy chạy file ingest_data.py trước.")
    retriever = None

# Cấu trúc nhận từ Frontend
class ChatRequest(BaseModel):
    session_id: str
    message: str

# Bộ nhớ tạm thời lưu lịch sử chat
chat_sessions = {}

# Prompt kết hợp RAG (Ngữ cảnh) và Lịch sử trò chuyện
SYSTEM_PROMPT = """
THÔNG TIN NGÂN HÀNG (Dữ liệu để trả lời):
{context}

LỊCH SỬ TRÒ CHUYỆN:
{chat_history}

Dựa vào THÔNG TIN NGÂN HÀNG ở trên, hãy trả lời câu hỏi sau của khách hàng: {question}
"""

prompt_template = PromptTemplate(
    input_variables=["context", "chat_history", "question"],
    template=SYSTEM_PROMPT
)

@app.post("/api/chat")
async def chat(request: ChatRequest):
    session_id = request.session_id
    user_msg = request.message

    # Khởi tạo phiên chat nếu chưa có
    if session_id not in chat_sessions:
        chat_sessions[session_id] = []

    try:
        # Lấy kiến thức (Context) từ Database
        context = ""
        if retriever:
            docs = retriever.invoke(user_msg)
            context = "\n".join([doc.page_content for doc in docs])

        # Lấy lịch sử trò chuyện (4 câu gần nhất để AI nhớ bối cảnh)
        recent_history = chat_sessions[session_id][-4:]
        history_text = "\n".join([f"{msg['role']}: {msg['content']}" for msg in recent_history])
        if not history_text: history_text = "Chưa có"

        # Định dạng câu lệnh đưa cho AI
        final_prompt = prompt_template.format(
            context=context,
            chat_history=history_text,
            question=user_msg
        )

        # Gọi mô hình Ollama xử lý
        bot_reply = llm.invoke(final_prompt).strip()

        # Lưu lại vào lịch sử
        chat_sessions[session_id].append({"role": "Khách", "content": user_msg})
        chat_sessions[session_id].append({"role": "Bot", "content": bot_reply})

        return {"reply": bot_reply}

    except Exception as e:
        print(f"Lỗi AI: {e}")
        return {"reply": "Dạ, hệ thống đang bận một chút, anh/chị kiểm tra lại xem Ollama đã chạy chưa nhé ạ."}