from langchain_core.documents import Document
from langchain_classic.retrievers import (
    MultiQueryRetriever,
    EnsembleRetriever
)
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_ollama import OllamaEmbeddings
from langchain_openai import ChatOpenAI
from langchain_community.retrievers import BM25Retriever

# --- Ollama 임베딩 모델 설정 ---
# base_url에 host.docker.internal을 사용하는 것이 핵심입니다.
embeddings = OllamaEmbeddings(
    model="bge-m3", # 혹은 사용 중인 임베딩 지원 모델 (예: mxbai-embed-large)
    base_url="http://host.docker.internal:11434"
)

llm = ChatOpenAI(
    model="llama3.1:8b",
    base_url="http://host.docker.internal:11434/v1",
    api_key="ollama"
)

# 기술 문서 샘플 데이터 (각 Retriever 특성이 드러나도록 구성)
tech_documents = [
    "REST API 인증 시스템 구현 가이드: JWT 토큰을 Authorization 헤더에 포함하여 API 요청을 인증하는 방법을 설명합니다. 토큰 생성, 검증, 갱신 과정을 포함한 전체 인증 플로우를 다룹니다.",

    "OAuth 2.0 프로토콜 완전 가이드: 사용자 인증을 위한 OAuth 2.0 구현 방법을 상세히 설명합니다. Authorization Code Flow, Client Credentials Flow 등 다양한 인증 플로우와 보안 고려사항을 포함합니다.",

    "데이터베이스 보안 연결 설정: SSL/TLS 인증서를 통한 데이터베이스 보안 연결 구성 방법을 설명합니다. 인증서 생성, 설치, 검증 과정과 연결 문자열 설정 방법을 다룹니다.",

    "GraphQL API 설계 및 최적화: GraphQL 스키마 정의, 쿼리 최적화, 성능 튜닝 방법에 대한 종합 가이드입니다. 복잡한 쿼리 처리와 캐싱 전략을 포함합니다.",

    "마이크로서비스 보안 아키텍처: 서비스 간 통신 보안, API 게이트웨이 인증, 서비스 메시 보안 구현 방법을 설명합니다. 분산 환경에서의 인증과 권한 관리 전략을 다룹니다.",

    "API 키 관리 시스템 구축: 토큰 기반 인증 메커니즘, API 키 생성 및 관리, 사용량 모니터링 시스템 구현 가이드입니다. 보안 토큰 저장과 순환 정책을 포함합니다.",

    "웹소켓 실시간 통신 보안: WebSocket 연결에서 실시간 데이터 전송 보안 처리 방법을 설명합니다. 연결 인증, 메시지 암호화, 세션 관리 방법을 다룹니다.",

    "Docker 컨테이너 보안 설정: 컨테이너 환경에서 환경 변수를 통한 보안 설정 관리, 시크릿 관리, 네트워크 보안 구성 방법을 설명합니다.",

    "클라우드 인프라 보안 가이드: AWS, Azure, GCP 환경에서의 보안 설정, IAM 정책, 네트워크 보안 그룹 구성 방법을 다룹니다. 클라우드 리소스 접근 제어와 모니터링을 포함합니다.",

    "모바일 앱 보안 구현: iOS, Android 앱에서의 보안 구현 방법, 생체 인증 연동, 앱 내 데이터 보호 방법을 설명합니다. 모바일 특화 보안 고려사항을 포함합니다."
]

# Document 객체로 변환
documents = [Document(page_content=doc) for doc in tech_documents]

# Chroma 벡터 스토어 생성
vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    collection_name="tech_docs_basic"
)

# 기본 벡터 스토어 리트리버 생성
basic_retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

# 검색 실행
query = "API 인증 방법"
basic_results = basic_retriever.invoke(query)

print("="*15 + " 1. 기본 VectorStoreRetriever 결과 " + "="*15)
print(f"검색 질의: {query}")
print(f"검색된 문서 수: {len(basic_results)}")
print()

for i, doc in enumerate(basic_results):
    print(f"{i+1}. {doc.page_content}")
    print()

# MultiQueryRetriever 생성
multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=basic_retriever,
    llm=llm
)

# 검색 실행
query = "API 인증 방법"
multi_results = multi_query_retriever.invoke(query)

print("="*18 + " 2. MultiQueryRetriever 결과 " + "="*18)
print(f"검색 질의: {query}")
print(f"검색된 문서 수: {len(multi_results)}")
print()

for i, doc in enumerate(multi_results):
    print(f"{i+1}. {doc.page_content}")
    print()

# BM25Retriever 생성 (키워드 기반 검색)
bm25_retriever = BM25Retriever.from_documents(documents)
bm25_retriever.k = 3

# EnsembleRetriever 생성 (벡터 검색 + 키워드 검색)
ensemble_retriever = EnsembleRetriever(
    retrievers=[basic_retriever, bm25_retriever],
    weights=[0.7, 0.3]
)

# 검색 실행
query = "API 인증 방법"
ensemble_results = ensemble_retriever.invoke(query)

print("="*20 + " 3. EnsembleRetriever 결과 " + "="*20)
print(f"검색 질의: {query}")
print(f"검색된 문서 수: {len(ensemble_results)}")
print()

for i, doc in enumerate(ensemble_results):
    print(f"{i+1}. {doc.page_content}")
    print()