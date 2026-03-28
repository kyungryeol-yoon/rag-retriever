from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import Chroma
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

llm = ChatOpenAI(
    model="llama3.1:8b",
    base_url="http://host.docker.internal:11434/v1",
    api_key="ollama"
)

# Compressor: LLM을 사용하여 문서에서 관련 부분만 추출
compressor = LLMChainExtractor.from_llm(llm)

# Compression Retriever: 검색 후 압축
compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=dense_retriever
)

# 테스트
query = "무선 마우스의 배터리 수명은?"
results = compression_retriever.invoke(query)

for doc in results:
    print(f"압축된 결과: {doc.page_content}")
# → 배터리 수명에 관련된 부분만 추출된다
# 원본: "무선 마우스: 가격 35,000원, 블루튜스 5.0 지원, 배터리 수명 6개월"
# 압축: "배터리 수명 6개월"