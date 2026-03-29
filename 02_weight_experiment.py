from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_openai import OpenAIEmbeddings
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document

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


# 가중치별 특성
weight_configs = {
    "Dense 중심 (0.7, 0.3)": [0.7, 0.3],   # 의미적 검색 우선
    "균형 (0.5, 0.5)":       [0.5, 0.5],   # 둘을 균형 있게
    "Sparse 중심 (0.3, 0.7)": [0.3, 0.7],  # 키워드 검색 우선
}


query = "무선 마우스 주문 ORD-2024-001"  # Dense와 Sparse 둘 다 필요한 질문

for name, weights in weight_configs.items():
    retriever = EnsembleRetriever(
        retrievers=[dense_retriever, sparse_retriever],
        weights=weights
    )
    results = retriever.invoke(query)
    print(f"\n[{name}] (Weights: {weights})")
    # 검색 결과가 2개보다 적을 수도 있으니 안전하게 순회
    for i, doc in enumerate(results[:2]):
        # 문서의 출처(metadata)도 같이 찍어보면 Dense/Sparse 중 어디서 왔는지 알기 쉬워요
        source = doc.metadata.get('source', 'unknown')
        content = doc.page_content[:50].replace('\n', ' ') # 줄바꿈 제거로 깔끔하게
        print(f"  Rank {i+1} [{source}]: {content}...")
    for doc in results[:2]:
        print(f"  → {doc.page_content[:50]}")