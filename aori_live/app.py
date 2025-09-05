import os, json
import streamlit as st
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from build_trends_live import build_faiss_from_trends

# ---------- 환경 로드 ----------
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ---------- 유틸: LLM으로 확장 키워드 + 시즌 태그 생성 ----------
def generate_keywords_and_tags(category: str, context: str) -> dict:
    month = datetime.now().month
    prompt = f"""
너는 한국어 마케터야. RAG 컨텍스트와 현재 달을 참고해서
1) '{category}' 분야 확장 키워드 8개
2) {month}월의 계절/이벤트 반영 시즌 태그 5개
를 생성해. 새로 뜨는 표현(신조어/트렌드)을 우선 고려해.

출력은 반드시 JSON:
{{
  "expand": ["...", "...", "...", "...", "...", "...", "...", "..."],
  "season_tags": ["...", "...", "...", "...", "..."]
}}

[RAG CONTEXT]
{context}
""".strip()

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.8,
    )
    text = resp.choices[0].message.content.strip()

    # JSON 파싱 시도 (실패하면 안전한 기본형 반환)
    try:
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError
        return {
            "expand": list(map(str, data.get("expand", [])))[:8],
            "season_tags": list(map(str, data.get("season_tags", [])))[:5],
        }
    except Exception:
        return {"expand": [], "season_tags": []}

# ---------- 유틸: 아이디어 생성 ----------
def generate_ideas(category: str, context: str, expand: list[str], season_tags: list[str]) -> str:
    month = datetime.now().month
    prompt = f"""
너는 인플루언서 콘텐츠 플래너야.
다음 정보를 바탕으로 '{category}' 분야에서 바로 찍을 수 있는 아이디어 3개를 제안해.
- 현재 {month}월
- 확장 키워드: {expand}
- 시즌 태그: {season_tags}

각 아이디어는
1) 제목(짧게)
2) 핵심 포인트 2개
3) 촬영 포맷(예: Shorts/Carousel/Live)
4) 근거(한 줄) — RAG 컨텍스트와 연결

형식은 번호 리스트로.

[RAG CONTEXT]
{context}
""".strip()

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
    )
    return resp.choices[0].message.content.strip()

# ---------- UI ----------
st.set_page_config(page_title="Aori Live RAG", page_icon="✨", layout="centered")
st.title("✨ Aori 실시간 콘텐츠 추천 (네이버 트렌드 RAG + 생성)")

category = st.text_input("분야 입력 (예: 뷰티, 패션, 헬스, 러닝, 게임)", "뷰티")

# 데이터 갱신
with st.sidebar:
    st.header("데이터")
    if st.button("네이버 트렌드 갱신"):
        with st.spinner("트렌드 수집 및 임베딩 중…"):
            build_faiss_from_trends(["뷰티","패션","게임","헬스","러닝"])
        st.success("갱신 완료! (추천 전에 새로고침 필요 없음)")

if st.button("추천 받기"):
    # 1) RAG: 벡터DB 로드 & 검색
    emb = OpenAIEmbeddings(model="text-embedding-3-small")
    vs = FAISS.load_local("faiss_live_trends", emb, allow_dangerous_deserialization=True)

    month = datetime.now().month
    query = f"{month}월 {category}"
    retrieved = vs.similarity_search(query, k=6)
    context = "\n".join([d.page_content for d in retrieved]) or "관련 트렌드가 충분치 않습니다."

    # 2) LLM: 확장 키워드 + 시즌 태그 생성
    with st.spinner("확장 키워드/시즌 태그 생성 중…"):
        gen = generate_keywords_and_tags(category, context)

    # 3) LLM: 콘텐츠 아이디어 생성
    with st.spinner("콘텐츠 아이디어 생성 중…"):
        ideas = generate_ideas(category, context, gen["expand"], gen["season_tags"])

    # 4) 출력
    st.subheader("RAG 컨텍스트 (요약 데이터)")
    st.code(context, language="text")

    st.subheader("AI 생성 키워드/시즌 태그")
    st.json(gen)

    st.subheader("추천 아이디어")
    st.write(ideas)
