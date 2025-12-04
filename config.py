"""
백엔드 설정 관리 모듈

이 모듈은 프로젝트 전체에서 사용되는 설정을 중앙에서 관리합니다.
.env 파일에서 환경 변수를 읽어와 Settings 데이터클래스로 제공하며,
LLM 및 임베딩 모델 인스턴스를 생성하는 팩토리 함수를 제공합니다.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from glob import glob
from dotenv import load_dotenv

# 🔧 수정: 프로젝트 루트 경로
# 기존: Path(__file__).resolve().parents[1]  (C:\Users\Playdata)
# 변경: 현재 파일이 있는 디렉토리 (C:\Users\Playdata\univ_django_backend)
PROJECT_ROOT = Path(__file__).resolve().parent  # 🔧 변경

# .env 파일에서 환경 변수 로드
env_path = PROJECT_ROOT / '.env'
load_dotenv(dotenv_path=env_path)


@dataclass
class Settings:
    """
    애플리케이션 전역 설정을 담는 데이터클래스

    모든 설정값은 .env 파일에서 읽어오며, 기본값도 제공합니다.
    """
    # API 키
    openai_api_key: str = os.getenv('OPENAI_API_KEY', '')

    data_dir: str = os.getenv("DATA_DIR", "data")
    # 여러 JSON을 한꺼번에 읽을 거면 *.json, 하나만 쓸 거면 university_data_cleaned.json 로 바꿔도 됨
    raw_json: str = os.getenv("RAW_JSON", "data/*.json")
    vector_store_path: str = os.getenv(
        "VECTORSTORE_PATH", "data/processed/courses.parquet"
    )
    vectorstore_dir: str = os.getenv("VECTORSTORE_DIR", "data/vector_db")
    major_detail_path: str = os.getenv("MAJOR_DETAIL_PATH", "data/major_detail.json")


    # LLM 설정
    llm_provider: str = os.getenv('LLM_PROVIDER', 'openai')  # LLM 제공자: openai, ollama, huggingface
    model_name: str = os.getenv('MODEL_NAME', 'gpt-4o-mini')  # 사용할 모델 이름

    # 임베딩 설정
    embedding_model_name: str = os.getenv('EMBEDDING_MODEL_NAME', 'text-embedding-3-small')  # 임베딩 모델 (한국어 특화)
    embedding_provider: str = os.getenv('EMBEDDING_PROVIDER', 'openai')  # 임베딩 제공자: openai, huggingface

    # Pinecone 설정 (전공 벡터 인덱스용)
    pinecone_api_key: str = os.getenv('PINECONE_API_KEY', '')
    pinecone_environment: str = os.getenv('PINECONE_ENVIRONMENT', '')
    pinecone_region: str = os.getenv('PINECONE_REGION', '')
    pinecone_cloud: str = os.getenv('PINECONE_CLOUD', 'aws')
    pinecone_index_name: str = os.getenv('PINECONE_INDEX_NAME', 'majors-index')
    pinecone_namespace: str = os.getenv('PINECONE_NAMESPACE', 'majors')
    pinecone_dimension: int = int(os.getenv('PINECONE_DIMENSION', '0') or '0')


def get_settings() -> Settings:
    """
    설정 인스턴스 반환

    Returns:
        Settings: .env 파일에서 로드된 설정값을 담은 Settings 인스턴스
    """
    return Settings()


def get_llm():
    """
    LLM(대형 언어 모델) 인스턴스를 생성하는 팩토리 함수

    .env 파일의 LLM_PROVIDER 설정에 따라 적절한 LangChain ChatModel을 생성합니다.

    지원하는 제공자:
      - openai: OpenAI API 또는 호환 서버 (vLLM, Together AI 등)
      - ollama: 로컬 Ollama 서버
      - huggingface: Hugging Face Inference API

    Returns:
        LangChain ChatModel 인스턴스 (ChatOpenAI, ChatOllama, ChatHuggingFace 중 하나)

    Raises:
        ValueError: 지원하지 않는 LLM_PROVIDER가 설정된 경우
    """
    settings = get_settings()
    provider = settings.llm_provider.lower()

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        base_url = os.getenv("OPENAI_API_BASE", None)

        if base_url:
            # 커스텀 OpenAI 호환 API 서버 사용
            return ChatOpenAI(
                model=settings.model_name,
                base_url=base_url,
                api_key=settings.openai_api_key,  # 🔧 명시적으로 키 전달
                temperature=0.1,
            )
        else:
            # 공식 OpenAI API 사용
            return ChatOpenAI(
                model=settings.model_name,
                api_key=settings.openai_api_key,  # 🔧 명시적으로 키 전달
                temperature=0.1,
            )

    elif provider == "ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            from langchain_community.chat_models import ChatOllama

        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

        return ChatOllama(
            model=settings.model_name,
            temperature=0.7,
            base_url=base_url,
        )

    elif provider == "huggingface":
        from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

        hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN", "")

        endpoint = HuggingFaceEndpoint(
            repo_id=settings.model_name,
            huggingfacehub_api_token=hf_token or None,
        )
        return ChatHuggingFace(llm=endpoint)

    else:
        raise ValueError(
            f"Unsupported LLM_PROVIDER: {settings.llm_provider}. "
            "Use one of ['openai', 'ollama', 'huggingface']."
        )


def resolve_path(path_str: str) -> Path:
    """
    경로 문자열을 프로젝트 루트 기준의 절대 경로로 변환
    """
    path = Path(path_str)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def expand_paths(path_pattern: str) -> list[Path]:
    """
    Glob 패턴을 확장하여 매칭되는 모든 파일 경로를 반환
    """
    pattern_path = resolve_path(path_pattern)
    matches = [Path(p) for p in glob(str(pattern_path))]
    if not matches:
        raise FileNotFoundError(f"No files matched pattern: {path_pattern}")
    return matches
