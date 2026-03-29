from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_openai import OpenAIEmbeddings
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document

import langchain
import langchain_community

print(f"LangChain Version: {langchain.__version__}")
print(f"Community Version: {langchain_community.__version__}")


# 샘플 문서
documents = [
    Document(page_content="무선 마우스: 가격 35,000원, 블루튜스 5.0 지원, 배터리 수명 6개월"),
    Document(page_content="블루튜스 키보드: 가격 55,000원, USB-C 충전, 기계식 키캡"),
    Document(page_content="주문 ORD-2024-001: 무선 마우스 1개, 결제 완료, 배송 중"),
    Document(page_content="주문 ORD-2024-002: 키보드 2개, 결제 완료, 배송 완료"),
    Document(page_content="환불 정책: 구매일부터 7일 이내 전액 환불 가능"),
]

# --- Ollama 임베딩 모델 설정 ---
# base_url에 host.docker.internal을 사용하는 것이 핵심입니다.
embedding_model = OllamaEmbeddings(
    model="bge-m3", # 혹은 사용 중인 임베딩 지원 모델 (예: mxbai-embed-large)
    base_url="http://host.docker.internal:11434"
)

# --- Dense Retriever (벡터 검색) ---
vectorstore = Chroma.from_documents(documents, embedding=embedding_model)
dense_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# --- Sparse Retriever (키워드 검색, BM25) ---
sparse_retriever = BM25Retriever.from_documents(documents, k=3)

# --- Hybrid Retriever (둘을 합침) ---
hybrid_retriever = EnsembleRetriever(
    retrievers=[dense_retriever, sparse_retriever],
    weights=[0.5, 0.5]  # 각각 50%씩 비중
)

# 테스트
queries = [
    "무선 마우스 가격이 얼마예요?",        # Dense가 강한 질문
    "ORD-2024-001 주문 상태가 어때요?",   # Sparse가 강한 질문 (고유 코드)
    "블루튜스 제품이 있나요?",            # 둘 다 작동하는 질문
]

for q in queries:
    print(f"\n=== Q: {q} ===")
    
    dense_results = dense_retriever.invoke(q)
    print(f"Dense:  {[d.page_content[:30] for d in dense_results]}")
    
    sparse_results = sparse_retriever.invoke(q)
    print(f"Sparse: {[d.page_content[:30] for d in sparse_results]}")
    
    hybrid_results = hybrid_retriever.invoke(q)
    print(f"Hybrid: {[d.page_content[:30] for d in hybrid_results]}")