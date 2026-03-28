from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_openai import OpenAIEmbeddings
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document

# Metadata가 붙은 문서들
documents_with_meta = [
    Document(
        page_content="무선 마우스: 가격 35,000원",
        metadata={"category": "product", "date": "2024-01-15"}
    ),
    Document(
        page_content="키보드: 가격 55,000원",
        metadata={"category": "product", "date": "2024-02-20"}
    ),
    Document(
        page_content="환불 정책: 7일 이내 전액 환불",
        metadata={"category": "policy", "date": "2024-01-01"}
    ),
    Document(
        page_content="배송 정책: 기본 배송 2~3일",
        metadata={"category": "policy", "date": "2024-03-10"}
    ),
]

# --- Ollama 임베딩 모델 설정 ---
# base_url에 host.docker.internal을 사용하는 것이 핵심입니다.
embedding_model = OllamaEmbeddings(
    model="bge-m3", # 혹은 사용 중인 임베딩 지원 모델 (예: mxbai-embed-large)
    base_url="http://host.docker.internal:11434"
)

vectorstore = Chroma.from_documents(documents_with_meta, embedding=embedding_model)

# 카테고리 = "product"인 문서만 검색
retriever_product = vectorstore.as_retriever(
    search_kwargs={
        "k": 3,
        "filter": {"category": "product"}
    }
)

results = retriever_product.invoke("가격이 얼마예요?")
for doc in results:
    print(f"[{doc.metadata['category']}] {doc.page_content}")
# → product 카테고리만 나온다