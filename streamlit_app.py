"""
LLM 에이전트 체인 시뮬레이터 (Streamlit)
--------------------------------------------------
make_agent / make_chain 구조를 웹 UI에서 직접 구성하고,
업로드한 파일을 RAG로 참조하며, 챗봇 형태로 테스트할 수 있는 도구입니다.

실행 방법:
    pip install -r requirements.txt
    streamlit run streamlit_app.py
"""

import io
import json

import numpy as np
import streamlit as st
from openai import OpenAI

# ----------------------------------------------------------------------
# 페이지 설정 (다른 st 명령보다 먼저 호출되어야 함)
# ----------------------------------------------------------------------
st.set_page_config(page_title="LLM 체인 시뮬레이터", page_icon="🔗", layout="wide")

# ----------------------------------------------------------------------
# 세션 상태 초기화
# ----------------------------------------------------------------------
def init_state():
    defaults = {
        "api_key": "",
        "model": "gpt-5.6",
        "embedding_model": "text-embedding-3-small",
        "agents": {},          # {agent_name: system_prompt}
        "chain_config": [],    # [{"type": "agent", "name": ...} | {"type": "prompt", "text": ...}]
        "rag_chunks": [],      # list[str]
        "rag_embeddings": [],  # list[list[float]]
        "rag_filenames": [],   # list[str] - 각 청크가 어느 파일에서 왔는지
        "chat_history": [],    # [{"role": "user"/"assistant", "content": ...}]
        "top_k": 3,
        "chunk_size": 500,
        "chunk_overlap": 50,
        "_loaded_config_fp": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()


# ----------------------------------------------------------------------
# 원본 로직 — 사용자가 제공한 response / make_agent / make_chain을 그대로 유지
# (client, model은 전역 변수 대신 인자로 받도록만 최소 수정)
# ----------------------------------------------------------------------
def response(system, user, client, model):
    """사용자가 제공한 response() 함수와 동일한 로직."""
    stream = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        stream=True,
    )
    full_response = ""
    for chunk in stream:
        content = chunk.choices[0].delta.content or ""
        full_response += content
    return full_response


def make_agent(system_prompt, client, model):
    """사용자가 제공한 make_agent()와 동일한 로직."""
    def LLM_agent(user):
        return response(system_prompt, user, client, model)
    return LLM_agent


def make_chain(*args):
    """사용자가 제공한 make_chain()과 완전히 동일한 로직 (수정 없음)."""
    def chain(user_input):
        current = user_input
        for step in args:
            if callable(step):
                current = step(current)
            elif isinstance(step, str):
                current = step + "\n" + current
        return current
    return chain


def make_traced_agent(name, system_prompt, client, model, trace_log):
    """
    make_agent를 감싸서 실행 로그(trace)를 남기는 버전.
    체인을 순회하는 핵심 로직은 여전히 make_chain을 그대로 사용합니다.
    """
    def LLM_agent(user_input):
        output = response(system_prompt, user_input, client, model)
        trace_log.append({"name": name, "input": user_input, "output": output})
        return output
    return LLM_agent


# ----------------------------------------------------------------------
# RAG 유틸리티
# ----------------------------------------------------------------------
def extract_text(uploaded_file):
    name = uploaded_file.name.lower()
    data = uploaded_file.getvalue()

    if name.endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError as e:
            raise RuntimeError("PDF를 읽으려면 'pip install pypdf'가 필요합니다.") from e
        reader = PdfReader(io.BytesIO(data))
        return "\n".join((page.extract_text() or "") for page in reader.pages)

    if name.endswith(".docx"):
        try:
            import docx
        except ImportError as e:
            raise RuntimeError("DOCX를 읽으려면 'pip install python-docx'가 필요합니다.") from e
        doc = docx.Document(io.BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs)

    # txt, md 등 일반 텍스트
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("cp949", errors="ignore")


def chunk_text(text, chunk_size=500, overlap=50):
    text = text.strip()
    if not text:
        return []
    chunks = []
    start = 0
    step = max(chunk_size - overlap, 1)
    while start < len(text):
        piece = text[start:start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        start += step
    return chunks


def get_embedding(text, client, model):
    result = client.embeddings.create(input=text, model=model)
    return result.data[0].embedding


def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else 0.0


def retrieve_chunks(query, client, embed_model, top_k):
    if not st.session_state.rag_chunks:
        return []
    query_emb = get_embedding(query, client, embed_model)
    sims = [cosine_similarity(query_emb, e) for e in st.session_state.rag_embeddings]
    ranked = sorted(zip(sims, st.session_state.rag_chunks), key=lambda x: x[0], reverse=True)
    return [c for _, c in ranked[:top_k]]


# ----------------------------------------------------------------------
# 사이드바 — API 설정 / RAG 설정 / 설정 저장·불러오기
# ----------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ API 설정")
    st.session_state.api_key = st.text_input(
        "OpenAI API Key",
        value=st.session_state.api_key,
        type="password",
        help="입력한 키는 이 브라우저 세션에만 유지되며 별도로 저장되지 않습니다.",
    )
    st.session_state.model = st.text_input("채팅 모델명", value=st.session_state.model)
    st.session_state.embedding_model = st.text_input(
        "임베딩 모델명 (RAG용)", value=st.session_state.embedding_model
    )

    st.divider()
    st.header("🔍 RAG 설정")
    st.session_state.top_k = st.slider("검색할 청크 수 (top_k)", 1, 10, st.session_state.top_k)
    st.session_state.chunk_size = st.number_input(
        "청크 크기 (문자 수)", min_value=100, max_value=3000,
        value=st.session_state.chunk_size, step=50,
    )
    st.session_state.chunk_overlap = st.number_input(
        "청크 오버랩 (문자 수)", min_value=0, max_value=500,
        value=st.session_state.chunk_overlap, step=10,
    )

    st.divider()
    st.header("💾 설정 저장 / 불러오기")
    config_export = json.dumps(
        {"agents": st.session_state.agents, "chain_config": st.session_state.chain_config},
        ensure_ascii=False, indent=2,
    )
    st.download_button(
        "현재 설정 다운로드 (JSON)", data=config_export,
        file_name="chain_config.json", mime="application/json",
        use_container_width=True,
    )
    uploaded_config = st.file_uploader("설정 파일 불러오기", type=["json"], key="config_uploader")
    if uploaded_config is not None:
        fp = f"{uploaded_config.name}_{uploaded_config.size}"
        if st.session_state._loaded_config_fp != fp:
            try:
                loaded = json.loads(uploaded_config.getvalue().decode("utf-8"))
                st.session_state.agents = loaded.get("agents", {})
                st.session_state.chain_config = loaded.get("chain_config", [])
                st.session_state._loaded_config_fp = fp
                st.success("설정을 불러왔습니다.")
            except Exception as e:
                st.error(f"불러오기 실패: {e}")

# ----------------------------------------------------------------------
# 메인 — 탭 구성
# ----------------------------------------------------------------------
st.title("🔗 LLM 에이전트 체인 시뮬레이터")
st.caption("make_agent / make_chain 구조를 직접 구성하고, RAG 기반 챗봇으로 테스트해보세요.")

tab_agents, tab_chain, tab_rag, tab_chat = st.tabs(
    ["🤖 에이전트 관리", "🔗 체인 구성", "📄 RAG 파일", "💬 챗봇"]
)

# ---- 탭 1: 에이전트 관리 ----
with tab_agents:
    st.subheader("에이전트 추가 / 수정")
    col1, col2 = st.columns([1, 2])
    with col1:
        agent_name = st.text_input("에이전트 이름", key="new_agent_name")
    with col2:
        agent_prompt = st.text_area("시스템 프롬프트", key="new_agent_prompt", height=120)

    if st.button("➕ 에이전트 저장"):
        if not agent_name.strip():
            st.warning("에이전트 이름을 입력해주세요.")
        elif not agent_prompt.strip():
            st.warning("시스템 프롬프트를 입력해주세요.")
        else:
            st.session_state.agents[agent_name] = agent_prompt
            st.success(f"'{agent_name}' 에이전트가 저장되었습니다. (동일 이름이 있으면 덮어씁니다)")

    st.divider()
    st.subheader("등록된 에이전트")
    if not st.session_state.agents:
        st.info("아직 등록된 에이전트가 없습니다.")
    else:
        for name, prompt in list(st.session_state.agents.items()):
            with st.expander(f"🤖 {name}"):
                st.text_area("시스템 프롬프트", value=prompt, key=f"view_{name}", height=100, disabled=True)
                if st.button("🗑️ 삭제", key=f"del_agent_{name}"):
                    del st.session_state.agents[name]
                    st.session_state.chain_config = [
                        s for s in st.session_state.chain_config
                        if not (s["type"] == "agent" and s["name"] == name)
                    ]
                    st.rerun()

# ---- 탭 2: 체인 구성 ----
with tab_chain:
    st.subheader("체인 스텝 추가")
    st.caption("make_chain(*args)에 들어가는 순서 그대로입니다. 에이전트 호출은 LLM을 실행하고, "
               "프롬프트 텍스트는 입력 앞에 그대로 삽입됩니다 (text + \"\\n\" + current).")
    step_type = st.radio("스텝 종류", ["에이전트 호출", "프롬프트 텍스트 삽입"], horizontal=True)

    if step_type == "에이전트 호출":
        if st.session_state.agents:
            chosen_agent = st.selectbox("에이전트 선택", list(st.session_state.agents.keys()))
            if st.button("➕ 체인에 추가", key="add_agent_step"):
                st.session_state.chain_config.append({"type": "agent", "name": chosen_agent})
                st.rerun()
        else:
            st.warning("먼저 '에이전트 관리' 탭에서 에이전트를 추가해주세요.")
    else:
        prompt_text = st.text_area("삽입할 프롬프트 텍스트", key="new_prompt_text")
        if st.button("➕ 체인에 추가", key="add_prompt_step"):
            if prompt_text.strip():
                st.session_state.chain_config.append({"type": "prompt", "text": prompt_text})
                st.rerun()
            else:
                st.warning("텍스트를 입력해주세요.")

    st.divider()
    st.subheader("현재 체인 구조")
    if not st.session_state.chain_config:
        st.info("체인에 스텝이 없습니다. (이 경우 챗봇은 입력을 그대로 반환합니다)")
    else:
        for i, step in enumerate(st.session_state.chain_config):
            colA, colB, colC, colD = st.columns([6, 1, 1, 1])
            with colA:
                if step["type"] == "agent":
                    st.markdown(f"**Step {i + 1}. 🤖 에이전트:** `{step['name']}`")
                else:
                    preview = step["text"][:60] + ("..." if len(step["text"]) > 60 else "")
                    st.markdown(f"**Step {i + 1}. 📝 프롬프트 삽입:** {preview}")
            with colB:
                if i > 0 and st.button("⬆️", key=f"up_{i}"):
                    cfg = st.session_state.chain_config
                    cfg[i - 1], cfg[i] = cfg[i], cfg[i - 1]
                    st.rerun()
            with colC:
                if i < len(st.session_state.chain_config) - 1 and st.button("⬇️", key=f"down_{i}"):
                    cfg = st.session_state.chain_config
                    cfg[i + 1], cfg[i] = cfg[i], cfg[i + 1]
                    st.rerun()
            with colD:
                if st.button("🗑️", key=f"del_step_{i}"):
                    st.session_state.chain_config.pop(i)
                    st.rerun()

# ---- 탭 3: RAG 파일 ----
with tab_rag:
    st.subheader("참조 파일 업로드")
    files = st.file_uploader(
        "txt / md / pdf / docx 파일을 올려주세요 (여러 개 선택 가능)",
        type=["txt", "md", "pdf", "docx"], accept_multiple_files=True,
    )
    if st.button("📥 파일 처리 (청킹 + 임베딩)"):
        if not st.session_state.api_key:
            st.error("먼저 사이드바에 API Key를 입력해주세요.")
        elif not files:
            st.warning("파일을 먼저 업로드해주세요.")
        else:
            client = OpenAI(api_key=st.session_state.api_key)
            try:
                with st.spinner("파일을 처리하는 중..."):
                    new_chunks, new_names = [], []
                    for f in files:
                        text = extract_text(f)
                        chunks = chunk_text(text, st.session_state.chunk_size, st.session_state.chunk_overlap)
                        new_chunks.extend(chunks)
                        new_names.extend([f.name] * len(chunks))

                    if not new_chunks:
                        st.warning("파일에서 추출된 텍스트가 없습니다.")
                    else:
                        progress = st.progress(0.0)
                        embeddings = []
                        for i, c in enumerate(new_chunks):
                            embeddings.append(get_embedding(c, client, st.session_state.embedding_model))
                            progress.progress((i + 1) / len(new_chunks))

                        st.session_state.rag_chunks.extend(new_chunks)
                        st.session_state.rag_embeddings.extend(embeddings)
                        st.session_state.rag_filenames.extend(new_names)
                        st.success(
                            f"{len(new_chunks)}개의 청크가 추가되었습니다. "
                            f"(현재 총 {len(st.session_state.rag_chunks)}개)"
                        )
            except Exception as e:
                st.error(f"파일 처리 중 오류가 발생했습니다: {e}")

    st.divider()
    st.subheader("등록된 RAG 청크")
    if not st.session_state.rag_chunks:
        st.info("아직 처리된 파일이 없습니다.")
    else:
        st.write(f"총 {len(st.session_state.rag_chunks)}개 청크가 등록되어 있습니다.")
        if st.button("🗑️ 전체 RAG 데이터 삭제"):
            st.session_state.rag_chunks = []
            st.session_state.rag_embeddings = []
            st.session_state.rag_filenames = []
            st.rerun()
        with st.expander("청크 미리보기"):
            for i, (c, fn) in enumerate(zip(st.session_state.rag_chunks, st.session_state.rag_filenames)):
                st.caption(f"[{i}] {fn}")
                st.text(c[:150] + ("..." if len(c) > 150 else ""))

# ---- 탭 4: 챗봇 ----
with tab_chat:
    st.subheader("체인 테스트 챗봇")

    if st.session_state.chain_config:
        summary = " → ".join(
            f"🤖{s['name']}" if s["type"] == "agent" else "📝텍스트"
            for s in st.session_state.chain_config
        )
        st.caption(f"현재 체인: user_input → {summary} → 응답")
    else:
        st.caption("체인이 비어 있습니다. '체인 구성' 탭에서 스텝을 추가해주세요.")

    use_rag = st.checkbox("RAG 컨텍스트 사용 (등록된 파일 참조)", value=bool(st.session_state.rag_chunks))

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_msg = st.chat_input("메시지를 입력하세요...")
    if user_msg:
        if not st.session_state.api_key:
            st.error("먼저 사이드바에 API Key를 입력해주세요.")
        else:
            st.session_state.chat_history.append({"role": "user", "content": user_msg})
            with st.chat_message("user"):
                st.markdown(user_msg)

            client = OpenAI(api_key=st.session_state.api_key)

            # 1) RAG: 관련 청크를 검색해 user_input 앞에 컨텍스트로 결합
            final_input = user_msg
            retrieved = []
            if use_rag and st.session_state.rag_chunks:
                try:
                    with st.spinner("관련 문서 검색 중..."):
                        retrieved = retrieve_chunks(
                            user_msg, client, st.session_state.embedding_model, st.session_state.top_k
                        )
                    if retrieved:
                        context_block = "\n\n".join(f"- {c}" for c in retrieved)
                        final_input = (
                            f"다음은 참고 문서에서 검색된 내용입니다:\n{context_block}\n\n"
                            f"위 내용을 참고하여 다음 질문에 답변하세요:\n{user_msg}"
                        )
                except Exception as e:
                    st.warning(f"RAG 검색 중 오류가 발생하여 문서 없이 진행합니다: {e}")

            # 2) 체인 실행 (make_agent / make_chain 원본 로직을 그대로 사용)
            trace_log = []
            steps = []
            final_output = ""
            try:
                for step in st.session_state.chain_config:
                    if step["type"] == "agent":
                        if step["name"] not in st.session_state.agents:
                            raise KeyError(f"'{step['name']}' 에이전트를 찾을 수 없습니다.")
                        steps.append(make_traced_agent(
                            step["name"], st.session_state.agents[step["name"]],
                            client, st.session_state.model, trace_log,
                        ))
                    else:
                        steps.append(step["text"])

                with st.chat_message("assistant"):
                    with st.spinner("체인 실행 중..."):
                        chain_fn = make_chain(*steps)
                        final_output = chain_fn(final_input)
                    st.markdown(final_output)

                    if retrieved:
                        with st.expander(f"🔍 참조된 문서 청크 ({len(retrieved)}개)"):
                            for c in retrieved:
                                st.caption(c)
                    if trace_log:
                        with st.expander("🔗 체인 실행 로그"):
                            for t in trace_log:
                                st.markdown(f"**{t['name']}** 실행")
                                st.text(f"입력: {t['input'][:200]}")
                                st.text(f"출력: {t['output'][:200]}")
            except Exception as e:
                final_output = f"⚠️ 오류가 발생했습니다: {e}"
                with st.chat_message("assistant"):
                    st.markdown(final_output)

            st.session_state.chat_history.append({"role": "assistant", "content": final_output})

    if st.session_state.chat_history and st.button("🧹 대화 초기화"):
        st.session_state.chat_history = []
        st.rerun()
