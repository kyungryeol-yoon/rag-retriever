
# 🚀 LangChain Retrieval Mastery
이 저장소는 **LangChain**과 **Ollama**를 활용하여 고성능 RAG(Retrieval-Augmented Generation) 시스템의 핵심인 다양한 검색(Retrieval) 전략을 실험하고 구현한 프로젝트입니다.

## 1. Hybrid Search (EnsembleRetriever)
가장 먼저 구현한 방식은 **Dense(의미 기반) 검색**과 **Sparse(키워드 기반) 검색**을 결합한 하이브리드 검색 방식입니다.

### 💡 주요 기능
* **Dense Retriever**: `Ollama`의 `bge-m3` 임베딩 모델을 사용해 문맥적 유사도를 측정합니다.
* **Sparse Retriever**: `BM25` 알고리즘을 사용하여 'ORD-2024-001'과 같은 고유 번호나 정확한 키워드 매칭을 수행합니다.
* **EnsembleRetriever**: 두 검색 결과의 가중치를 조절(`weights=[0.5, 0.5]`)하여 상호 보완적인 검색 결과를 도출합니다.



### 🛠️ 핵심 구현 포인트
1.  **Ollama Docker 연결**: 컨테이너 환경에서 로컬 Ollama에 접근하기 위해 `base_url="http://host.docker.internal:11434"`를 설정했습니다.
2.  **모듈 경로 최적화**: 최신 LangChain 버전 환경에 맞춰 `langchain_classic.retrievers`에서 `EnsembleRetriever`를 호출합니다.
3.  **검색 성능 비교**: 각 쿼리(의미 중심 vs 키워드 중심)에 대해 Dense, Sparse, Hybrid 결과가 어떻게 다른지 직관적으로 비교할 수 있도록 설계했습니다.

### 🏃 실행 방법 (uv 기반)
이 프로젝트는 최신 패키지 매니저인 `uv`를 사용합니다.

```bash
# 1. 의존성 설치 (uv.lock 기반)
uv sync

# 2. Ollama 서버 확인 (bge-m3 모델 필요)
ollama pull bge-m3

# 3. 스크립트 실행
uv run 01_ensemble_retriever.py
```

### ⚠️ Troubleshooting Notes
* **Python 3.14 Compatibility**: 현재 `langchain-core`가 Python 3.14 환경에서 Pydantic V1 관련 UserWarning을 발생시킬 수 있습니다. 코드 실행에는 지장이 없으나 안정성을 위해 3.12 환경을 권장합니다.
* **Module Path**: `langchain` 1.x 버전에서는 기존 리트리버 경로가 변경되었으므로 `langchain-classic` 패키지 설치가 필요합니다.

---

## 2. Weight Optimization (Ensemble Strategy)
하이브리드 검색에서 **Dense(의미)**와 **Sparse(키워드)**의 비중을 어떻게 조절하느냐에 따라 검색 결과의 우선순위가 어떻게 변하는지 분석한 실험입니다.

### 💡 주요 기능
* **Weight Configuration**: 동일한 쿼리에 대해 세 가지 가중치 조합(`0.7:0.3`, `0.5:0.5`, `0.3:0.7`)을 적용하여 리트리버의 성격 변화를 관찰합니다.
* **복합 쿼리 테스트**: "무선 마우스(의미)"와 "ORD-2024-001(키워드)"이 섞인 질문을 통해 각 가중치 모델이 어떤 문서를 1순위로 올리는지 확인합니다.



### 🛠️ 핵심 구현 포인트
1.  **동적 리트리버 생성**: `weight_configs` 딕셔너리를 순회하며 실시간으로 `EnsembleRetriever`를 생성해 테스트 효율성을 높였습니다.
2.  **결과 가독성 최적화**: `page_content[:50]` 슬라이싱을 통해 긴 문장도 한눈에 비교할 수 있도록 출력 형식을 가공했습니다.
3.  **랭킹 분석**: 단순 검색을 넘어 `Rank 1`, `Rank 2` 등 순위별 결과를 출력하여 가중치의 실질적인 영향력을 파악합니다.

### 📊 실험 결과 가이드 (Analysis)
* **Dense 중심 (0.7:0.3)**: "무선 마우스"라는 단어의 의미와 관련된 제품 설명 문서가 상단에 올 확률이 높습니다.
* **Sparse 중심 (0.3:0.7)**: "ORD-2024-001"이라는 정확한 주문 번호가 포함된 데이터가 최우선으로 검색됩니다.
* **균형 (0.5:0.5)**: 두 특징이 적절히 섞여, 문맥상 관련이 있으면서도 키워드가 일치하는 문서가 상위권에 배치됩니다.

### 🏃 실행 방법
```bash
# 두 번째 실험 스크립트 실행
uv run 02_weight_experiment.py
```

---

## 3. Metadata Filtering (Selective Retrieval)
모든 문서에서 검색하는 것이 아니라, 특정 조건(카테고리, 날짜 등)에 맞는 문서들만 대상으로 검색을 수행하여 정확도를 높이는 기법입니다.

### 💡 주요 기능
* **Metadata Attachment**: 각 `Document` 객체에 `category`, `date` 등 추가 정보를 부여하여 구조화된 데이터를 관리합니다.
* **Filter-based Retrieval**: `Chroma` 벡터스토어의 `filter` 인자를 사용하여 특정 조건(예: `category: product`)을 만족하는 문서만 1차적으로 걸러낸 뒤 검색을 수행합니다.



### 🛠️ 핵심 구현 포인트
1.  **`search_kwargs` 활용**: `as_retriever` 선언 시 `search_kwargs` 안에 `filter` 딕셔너리를 전달하여 검색 엔진에 필터링 조건을 주입합니다.
2.  **데이터 무결성**: 질문이 "가격이 얼마예요?"와 같이 포괄적이더라도, 정책(policy) 문서를 제외하고 오직 제품(product) 문서 내에서만 답변 후보를 찾으므로 시스템의 목적에 맞는 결과를 보장합니다.
3.  **Chroma 최적화**: LangChain 인터페이스를 통해 ChromaDB의 `where` 절 기능을 간결하게 구현했습니다.

### 📊 필터링 효과
* **필터링 미적용 시**: "가격이 얼마예요?" 질문에 대해 "환불 정책"이나 "배송 정책" 문서가 유사도에 따라 섞여 나올 수 있음.
* **필터링 적용 시**: 오직 `무선 마우스`, `키보드`와 같은 상품 관련 문서만 결과로 반환됨.

### 🏃 실행 방법
```bash
# 세 번째 실험 스크립트 실행 (메타데이터 필터링)
uv run 03_metadata_filter.py
```

---

## 4. Contextual Compression (Precision Extraction)
검색된 문서 전체를 LLM에게 전달하는 대신, 질문과 직접적으로 관련된 핵심 내용만 추출(압축)하여 전달하는 고급 검색 기법입니다.

### 💡 주요 기능
* **LLMChainExtractor**: LLM을 사용해 검색된 각 문서에서 질문에 대한 답이 될 수 있는 문장만 필터링하고 추출합니다.
* **ContextualCompressionRetriever**: 기본 리트리버(`dense_retriever`) 위에 압축기(`compressor`)를 씌워, 검색 결과의 노이즈를 제거합니다.



### 🛠️ 핵심 구현 포인트
1.  **LLM 활용 지능적 추출**: 단순 키워드 매칭이 아니라 LLM(`llama3.1`)이 문맥을 이해하여 필요한 정보(예: "배터리 수명 6개월")만 남기고 나머지는 삭제합니다.
2.  **Ollama OpenAI 호환 API**: `ChatOpenAI` 클래스를 사용하여 로컬 Ollama 엔진(`llama3.1:8b`)에 `/v1` 엔드포인트로 연결하여 처리합니다.
3.  **Token 절약**: LLM 답변 생성 단계로 넘어가기 전 문서의 길이를 획기적으로 줄여, 프롬프트 토큰 사용량을 최적화하고 모델이 더 정확한 답변을 하도록 돕습니다.

### 📊 결과 예시
* **Raw Result**: "무선 마우스: 가격 35,000원, 블루투스 5.0 지원, 배터리 수명 6개월"
* **Compressed Result**: "배터리 수명 6개월"
* **효과**: 질문과 무관한 가격, 블루투스 버전 등의 정보는 제거되고 핵심 답변만 남습니다.

### 🏃 실행 방법
```bash
# 네 번째 실험 스크립트 실행 (문맥 압축 검색)
uv run 04_contextual_compression.py
```

---

## 5. MultiQueryRetriever (Query Expansion)
사용자의 질문이 모호하거나 너무 짧을 때, LLM을 활용해 질문을 다양한 관점으로 재해석(Expansion)하여 검색의 누락을 방지하는 기법입니다.

### 💡 주요 기능
* **Query Generation**: 입력된 하나의 질문을 바탕으로 LLM(`llama3.1`)이 유사한 의미를 가진 3~5개의 다른 질문을 생성합니다.
* **Result Union**: 생성된 모든 질문으로 각각 검색을 수행한 뒤, 중복을 제거하고 모든 관련 문서들을 합쳐서 반환합니다.



### 🛠️ 핵심 구현 포인트
1.  **질문의 다양성 확보**: "API 인증 방법"이라는 단순한 질문을 "JWT 토큰 구현", "OAuth 2.0 보안 플로우", "API 권한 관리 전략" 등으로 확장하여 검색 범위(Recall)를 극대화합니다.
2.  **LLM 기반 지능형 검색**: 단순 키워드 매칭의 한계를 넘어, 질문자의 의도를 파악한 검색이 가능해집니다.
3.  **Retriever Chain**: 기존의 `basic_retriever`나 `ensemble_retriever`를 내부 리트리버로 감싸서(Wrap) 사용할 수 있어 확장성이 뛰어납니다.

### 📊 기대 효과
* **사용자 친화적**: 사용자가 전문 용어를 정확히 몰라도 LLM이 대신 전문적인 질문으로 변환해 검색해 줍니다.
* **검색 누락 방지**: 벡터 유사도 검색에서 거리상 아깝게 놓쳤던 문서들을 다른 각도의 질문을 통해 찾아낼 수 있습니다.

### 🏃 실행 방법
```bash
# 다섯 번째 실험 스크립트 실행 (질문 확장 검색)
uv run 05_multi_query_retriever.py
```

---

1.  **Ensemble**: 도구의 다양화 (BM25 + Vector)
2.  **Weight**: 도구 간의 비중 조절
3.  **Filter**: 메타데이터를 이용한 범위 제한
4.  **Compression**: 검색 내용의 핵심 요약
5.  **MultiQuery**: 질문의 다각화

---

### 🛠️ 이 파이프라인의 강점 (왜 이렇게 하나요?)

1.  **확장성 (Multi-Query)**: 사용자가 "토큰 어떻게 써요?"라고 대충 물어도, 시스템은 내부적으로 "API 인증에서 JWT 사용법", "Authorization 헤더 구성 방식" 등으로 질문을 똑똑하게 늘려서 검색합니다.
2.  **정확성 (Ensemble)**: LLM이 늘려준 질문들을 키워드(BM25)와 의미(Vector) 두 가지 방식으로 꼼꼼하게 찾습니다.
3.  **효율성 (Compression)**: 검색된 문서가 길더라도 LLM 답변 생성에 꼭 필요한 핵심 문장(예: "JWT 토큰을 Authorization 헤더에 포함")만 추출해서 넘겨줍니다. 이는 LLM의 답변 품질을 높이고 비용(토큰)을 절약합니다.

---

## 6. Integrated Advanced Pipeline (The Final Boss)
지금까지 배운 모든 기법을 결합하여 구축한 **End-to-End 검색 파이프라인**입니다.

### 💡 파이프라인 흐름
1.  **MultiQuery**: 질문을 다각화하여 '그물'을 넓게 펼칩니다.
2.  **Hybrid (Ensemble)**: 넓게 펼친 그물로 키워드와 의미를 모두 낚아올립니다.
3.  **Compression**: 낚아올린 정보 중 '진짜배기'만 골라내어 압축합니다.

### 🚀 사용 가치
이 구조는 단순히 문서를 찾는 것을 넘어, **질문의 의도를 파악하고 최적의 정보만 추출**하는 지능형 검색 시스템의 기초가 됩니다. 실무 수준의 RAG 아키텍처를 설계할 때 가장 강력한 기준점이 됩니다.

---

**Tech Stack Summary:**
* **Orchestration**: LangChain v1 (with `langchain-classic`)
* **Local LLM/Embedding**: Ollama (`llama3.1:8b`, `bge-m3`)
* **Vector Database**: ChromaDB
* **Package Manager**: `uv` (Fast & Deterministic)
* **Language**: Python 3.14 (Pre-release testing)