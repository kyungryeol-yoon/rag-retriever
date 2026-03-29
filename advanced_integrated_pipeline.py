from langchain_core.documents import Document
from langchain_classic.retrievers import (
    MultiQueryRetriever,
    EnsembleRetriever,
    ContextualCompressionRetriever
)
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_ollama import OllamaEmbeddings
from langchain_openai import ChatOpenAI

# 1. 모델 설정 (Ollama & OpenAI-Compatible API)
embeddings = OllamaEmbeddings(
    model="bge-m3",
    base_url="http://host.docker.internal:11434"
)

llm = ChatOpenAI(
    model="llama3.1:8b",
    base_url="http://host.docker.internal:11434/v1",
    api_key="ollama"
)

# 2. 샘플 데이터 준비 (이전 기술 문서 활용)
tech_documents = [
    "REST API 인증 시스템 구현 가이드: JWT 토큰을 Authorization 헤더에 포함하여 인증합니다.",
    "OAuth 2.0 프로토콜 완전 가이드: Authorization Code Flow 등 다양한 인증 플로우를 다룹니다.",
    "데이터베이스 보안 연결 설정: SSL/TLS 인증서를 통한 보안 연결 구성 방법을 설명합니다.",
    "GraphQL API 설계 및 최적화: 스키마 정의 및 쿼리 최적화 방법을 다룹니다.",
    "마이크로서비스 보안 아키텍처: 서비스 간 통신 보안 및 API 게이트웨이 인증을 다룹니다."
]
documents = [Document(page_content=doc, metadata={"source": "tech_manual"}) for doc in tech_documents]

# 3. 기본 리트리버 구성 (Dense & Sparse)
vectorstore = Chroma.from_documents(documents, embeddings)
dense_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
sparse_retriever = BM25Retriever.from_documents(documents)
sparse_retriever.k = 5

# 4. 단계별 통합 실행

# [Step 1] Hybrid Search: 의미와 키워드를 동시에 잡음
ensemble_retriever = EnsembleRetriever(
    retrievers=[dense_retriever, sparse_retriever],
    weights=[0.6, 0.4]
)

# [Step 2] MultiQuery: 질문을 다각화하여 검색 범위 확장
# 하이브리드 리트리버를 멀티쿼리로 감쌉니다.
multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=ensemble_retriever,
    llm=llm
)

# [Step 3] Contextual Compression: 마지막으로 핵심 정보만 정밀 추출
# 멀티쿼리 결과로 나온 문서들 중 질문과 가장 밀접한 부분만 골라냅니다.
compressor = LLMChainExtractor.from_llm(llm)
final_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=multi_query_retriever
)

# 5. 최종 테스트
query = "API 인증할 때 토큰은 어떻게 써요?"
print(f"🔍 최종 검색 시작: {query}\n")

final_results = final_retriever.invoke(query)

print("="*20 + " 최종 결과 (Advanced RAG) " + "="*20)
if not final_results:
    print("관련 내용을 찾지 못했습니다.")
for i, doc in enumerate(final_results):
    print(f"[{i+1}] {doc.page_content}")
    print("-" * 50)