# ☀️ 온하루 (On-HARU)

치매·경도인지장애 어르신의 일상 건강 대화를 돕는 한국어 챗봇입니다. 진단이나 처방은 하지 않고, 어르신의 말을 천천히 되물어 이해한 뒤 생활 속 자기관리를 안내하며, 위험 신호가 보이면 곧바로 도움을 요청하도록 안내합니다. 모든 모델은 로컬에서 동작해 대화가 외부 언어모델 서비스로 나가지 않습니다.

*HARU — Healthcare Assistant Respecting the User*

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109+-green.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 🎮 해보기

👉 **[온하루 웹에서 체험하기](https://yugwon-macmini.tail7f37ba.ts.net/doctor/)**

휴대폰과 컴퓨터 브라우저에서 바로 열리고, 홈 화면에 추가하면 앱처럼 쓸 수 있습니다. 연구 목적으로 운영하는 데모이므로 실제 건강 상담은 의료 전문가와 하시기 바랍니다.

## ✨ 주요 기능

- 🗣️ **글과 음성 대화**: 글로 쓰거나 말로 대화합니다. 음성 답변은 문장 단위로 나누어 읽어 첫 소리가 빨리 나옵니다
- 🧭 **의도·위험 판단**: 매 발화를 응답 전에 먼저 검사해, 응급 신호는 일반 대화를 건너뛰고 짧은 도움 요청 안내로 보냅니다
- 📚 **건강 지식 검색**: 27개 일상 건강 범주의 문서 검색(pgvector)과 지식그래프 검색(Neo4j GraphRAG)을 함께 씁니다
- 🧠 **기억과 프로필**: 최근 대화와 요약, 동의한 경우의 건강 정보를 다음 대화에 반영합니다
- 📱 **여러 기기에서 쓰기**: 쓰던 기기에서 10분짜리 일회용 링크를 만들어 다른 기기를 연결합니다

## 🛠️ 기술 스택

| 구성요소 | 기술 |
|---------|------|
| **백엔드** | FastAPI, LangGraph (Python 3.12+) |
| **LLM** | Gemma 4 E2B·E4B, LoRA 파인튜닝 후 Q4_K_M 양자화 (Ollama) |
| **임베딩** | nlpai-lab/KURE-v1 (1024차원) |
| **검색** | PostgreSQL + pgvector, Neo4j 지식그래프 |
| **음성** | Cohere Transcribe 2.0 nano (MLX) / MeloTTS |
| **형태소 분석** | Bareun |
| **프론트엔드** | 웹 (`web/`), Gradio (`spaces/`, `render/`) |
| **배포** | Mac mini M4 네이티브 실행 (launchd) |

## 🔀 대화 처리 흐름

`POST /chat`은 LangGraph 상태 기계(`app/graph/graph.py`)를 거칩니다.

```
preprocess → classify_intent → ┬─ emergency ───────→ retrieve → generate_response → save_conversation
                               ├─ general   ───────────────────→ generate_response → save_conversation
                               └─ needs_retrieval ─→ retrieve → generate_response → save_conversation
```

- **의도 분류** (`app/graph/intent_classifier.py`): 키워드 규칙 → 임베딩 프로토타입 → 검색 기반 보정의 3단계이며 LLM을 부르지 않습니다.
- **건강 신호 분석** (`app/preprocessing/`): 빠른 키워드 필터에 걸린 발화만 형태소 분석과 의료 개체 인식을 거쳐 위험도를 매깁니다.
- **응답 생성**: 의도별 시스템 프롬프트(`app/config.py`)로 짧은 문장, 한 번에 한 질문, 되묻기로 끝맺기를 지키게 합니다.

## 🚀 빠른 시작

### 1. 환경 설정

```bash
git clone https://github.com/YugwonWon/rag-healthcare.git
cd rag-healthcare

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env   # DB 접속 정보, 관리자 비밀번호 등을 채웁니다
```

PostgreSQL(pgvector 확장)과 Neo4j가 필요합니다. 지식그래프 없이 쓰려면 `GRAPHRAG_ENABLED=false`로 두면 문서 검색만 씁니다.

### 2. 모델 준비

[Ollama](https://ollama.com)를 설치하고 `.env`의 `OLLAMA_MODEL`에 쓸 모델 이름을 넣습니다. 파인튜닝한 GGUF는 `models/Modelfile.<모델명>`으로 등록합니다.

```bash
ollama create gemma4-e2b-counseling-q4 -f models/Modelfile.gemma4-e2b-counseling-q4
```

### 3. 데이터 적재

```bash
python scripts/rebuild_pgvector_db.py   # data/healthcare_docs, data/conversations → pgvector
python scripts/build_neo4j_kg.py        # 지식그래프 구축 (선택)
```

pgvector가 비어 있으면 서버가 처음 뜰 때 문서를 자동으로 적재합니다.

### 4. 서버 실행

```bash
./server.sh                   # 개발 서버 (자동 재시작)
./deploy_local.sh             # 로컬 상시 실행 (--status / --stop / --restart)

curl http://localhost:8000/health
```

## 📁 프로젝트 구조

```
rag-healthcare/
├── app/
│   ├── main.py               # API 서버
│   ├── config.py             # 설정과 시스템 프롬프트
│   ├── graph/                # LangGraph 대화 흐름, 의도 분류
│   ├── preprocessing/        # 건강 신호 감지 (형태소·N-gram·의료 개체)
│   ├── knowledge_graph/      # Neo4j GraphRAG
│   ├── voice/                # 음성 인식·합성, 음성 스트리밍
│   ├── model/                # Ollama 클라이언트
│   ├── langchain_store.py    # pgvector·세션·프로필 저장소
│   └── test/
├── web/                      # 웹 프론트엔드
├── spaces/  render/          # Gradio 프론트엔드
├── finetuning/               # LoRA 학습, 벤치마크, 평가 스크립트
├── scripts/                  # 적재·배포·운영 스크립트
└── data/                     # 건강 문서, 상담 대화 예제
```

## 🔌 주요 API

| 메서드 | 경로 | 설명 |
|--------|------|------|
| `GET` | `/health` | 서버 상태 |
| `POST` | `/session` | 닉네임으로 세션 시작 |
| `POST` | `/session/link` · `/session/redeem` | 다른 기기 연결 링크 발급 · 사용 |
| `POST` | `/chat` | 글 대화 |
| `WS` | `/ws/voice-chat` | 음성 대화 (문장 단위 스트리밍) |
| `POST` | `/stt` · `/tts` | 음성 인식 · 합성 |
| `GET` `POST` | `/profile/me` | 내 프로필 조회 · 저장 (세션 토큰 필요) |
| `POST` | `/greeting` | 이전 대화를 반영한 인사말 |

## 🎓 파인튜닝

`finetuning/`은 독립된 파이프라인이며, 의존성은 `finetuning/requirements.txt`로 따로 설치합니다.

- 상담 대화 예제 → 학습 데이터: `prepare_finetuning_data.py`
- LoRA 학습(MLX): `train_mlx_patched.py`, 설정은 `configs/`
- 한국어 벤치마크로 일반 언어 능력 손실 확인: `benchmark_korean.py`, `tally_damage.py`
- 어댑터 병합과 GGUF 변환: `merge_and_convert.py` → `ollama create`

자세한 내용은 [파인튜닝 가이드](docs/FINETUNING_GUIDE.md)를 참조하세요.

## 📖 문서

- [파인튜닝 가이드](docs/FINETUNING_GUIDE.md)
- [데이터 준비 가이드](docs/DATA_PREPARATION.md)

## 📚 관련 연구

**심사 중**

- Dongseon Kim, Yugwon Won, Yeongran Park, Jung Hyun Kim. *Lessons from Developing a Person-Centered Conversational Agent for People Living with Dementia: A Research-through-Design Study.*

**게재**

- Kim, D. S., Won, Y., & Jung, I. (2026). [LLM-enhanced Health Monitoring and Intervention for People with Dementia: Data Extraction and Conversation Design](https://journal.gerontechnology.org/currentIssueContent.aspx?aid=4815). *Gerontechnology*, 25(s). https://doi.org/10.4017/gt.2026.25.2.1390.3

## 📄 라이선스

이 프로젝트는 MIT 라이선스 하에 배포됩니다. 자세한 내용은 [LICENSE](LICENSE) 파일을 참조하세요.

## 💬 문의

질문이나 제안이 있으시면 Issue를 생성해주세요.
