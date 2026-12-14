import streamlit as st
import pypdf
import sqlite3
import base64
import io
from PIL import Image
import json
import os
from openai import OpenAI

# ==============================================================================
# 🔑 [API 키]
# 키는 코드에 적지 않고 .streamlit/secrets.toml (로컬) 또는
# Streamlit Cloud의 Secrets 설정에서 읽어옵니다.
# 키가 설정되어 있으면 사이드바에 입력 칸이 보이지 않습니다.
# ==============================================================================
def get_secret(name):
    try:
        return st.secrets.get(name, "")
    except Exception:
        return ""

SECRET_GROQ_KEY = get_secret("GROQ_API_KEY")
SECRET_OPENROUTER_KEY = get_secret("OPENROUTER_API_KEY")

# --- 1. 외부 CSS 불러오기 ---
def load_css(css_filename="style.css"):
    if os.path.exists(css_filename):
        with open(css_filename, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# --- 2. 로컬 DB 초기화 (자동 마이그레이션 적용) ---
def init_db():
    conn = sqlite3.connect("novamind_data.db")
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS notebooks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE
                )''')
    c.execute('''CREATE TABLE IF NOT EXISTS sources (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    notebook_id INTEGER,
                    filename TEXT,
                    page_count INTEGER,
                    text_content TEXT,
                    FOREIGN KEY(notebook_id) REFERENCES notebooks(id) ON DELETE CASCADE
                )''')
    c.execute('''CREATE TABLE IF NOT EXISTS quiz_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    notebook_id INTEGER,
                    date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    subject TEXT, question TEXT, answer TEXT, user_answer TEXT, is_correct INTEGER
                )''')
    c.execute('''CREATE TABLE IF NOT EXISTS saved_notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    notebook_id INTEGER,
                    date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    title TEXT, content TEXT
                )''')

    # DB 컬럼 누락 방지 자동 추가
    for table in ['sources', 'quiz_history', 'saved_notes']:
        c.execute(f"PRAGMA table_info({table})")
        cols = [column[1] for column in c.fetchall()]
        if 'notebook_id' not in cols:
            try:
                c.execute(f"ALTER TABLE {table} ADD COLUMN notebook_id INTEGER DEFAULT 1")
            except Exception:
                pass
    
    c.execute("SELECT count(*) FROM notebooks")
    if c.fetchone()[0] == 0:
        c.execute("INSERT INTO notebooks (name) VALUES (?)", ("경영정보론",))
    conn.commit()
    conn.close()

# DB Helper 함수들
def get_notebooks():
    conn = sqlite3.connect("novamind_data.db")
    c = conn.cursor()
    c.execute("SELECT id, name FROM notebooks ORDER BY id ASC")
    rows = c.fetchall()
    conn.close()
    return rows

def add_notebook(name):
    if not name.strip(): return
    conn = sqlite3.connect("novamind_data.db")
    c = conn.cursor()
    try:
        c.execute("INSERT INTO notebooks (name) VALUES (?)", (name.strip(),))
        conn.commit()
    except sqlite3.IntegrityError:
        pass
    conn.close()

def delete_notebook(notebook_id):
    conn = sqlite3.connect("novamind_data.db")
    c = conn.cursor()
    c.execute("DELETE FROM notebooks WHERE id = ?", (notebook_id,))
    c.execute("DELETE FROM sources WHERE notebook_id = ?", (notebook_id,))
    c.execute("DELETE FROM quiz_history WHERE notebook_id = ?", (notebook_id,))
    c.execute("DELETE FROM saved_notes WHERE notebook_id = ?", (notebook_id,))
    conn.commit()
    conn.close()

def save_sources_to_db(notebook_id, source_list):
    conn = sqlite3.connect("novamind_data.db")
    c = conn.cursor()
    c.execute("DELETE FROM sources WHERE notebook_id = ?", (notebook_id,))
    for filename, page_cnt, content in source_list:
        c.execute("INSERT INTO sources (notebook_id, filename, page_count, text_content) VALUES (?, ?, ?, ?)",
                  (notebook_id, filename, page_cnt, content))
    conn.commit()
    conn.close()

def load_sources_from_db(notebook_id):
    conn = sqlite3.connect("novamind_data.db")
    c = conn.cursor()
    c.execute("SELECT filename, page_count, text_content FROM sources WHERE notebook_id = ?", (notebook_id,))
    rows = c.fetchall()
    conn.close()
    return rows

def save_quiz_result(notebook_id, subject, question, answer, user_answer, is_correct):
    conn = sqlite3.connect("novamind_data.db")
    c = conn.cursor()
    c.execute("INSERT INTO quiz_history (notebook_id, subject, question, answer, user_answer, is_correct) VALUES (?, ?, ?, ?, ?, ?)",
              (notebook_id, subject, question, answer, user_answer, 1 if is_correct else 0))
    conn.commit()
    conn.close()

def get_wrong_answers(notebook_id):
    conn = sqlite3.connect("novamind_data.db")
    c = conn.cursor()
    c.execute("SELECT id, subject, question, answer, user_answer FROM quiz_history WHERE notebook_id = ? AND is_correct = 0 ORDER BY date DESC", (notebook_id,))
    rows = c.fetchall()
    conn.close()
    return rows

def save_studio_note(notebook_id, title, content):
    conn = sqlite3.connect("novamind_data.db")
    c = conn.cursor()
    c.execute("INSERT INTO saved_notes (notebook_id, title, content) VALUES (?, ?, ?)", (notebook_id, title, content))
    conn.commit()
    conn.close()

def get_saved_notes(notebook_id):
    conn = sqlite3.connect("novamind_data.db")
    c = conn.cursor()
    c.execute("SELECT id, date, title, content FROM saved_notes WHERE notebook_id = ? ORDER BY date DESC", (notebook_id,))
    rows = c.fetchall()
    conn.close()
    return rows

init_db()

# --- 3. 초고속 스트리밍 AI 함수 (404 발생 시 openrouter/free 자동 우회) ---
def stream_ai_model(provider, model_name, api_key, prompt_text):
    if not api_key or not api_key.strip():
        yield "⚠️ API Key가 설정되지 않았습니다. 사이드바에서 Key를 확인해 주세요."
        return

    clean_key = api_key.strip()
    target_model = model_name

    try:
        if "Groq" in provider:
            client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=clean_key)
        else:
            client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=clean_key)

        response = client.chat.completions.create(
            model=target_model,
            messages=[{"role": "user", "content": prompt_text}],
            stream=True
        )

        for chunk in response:
            if chunk.choices and len(chunk.choices) > 0:
                delta = chunk.choices[0].delta
                if hasattr(delta, 'content') and delta.content:
                    yield delta.content

    except Exception as e:
        err_msg = str(e)
        if "OpenRouter" in provider or "404" in err_msg or "unavailable" in err_msg:
            try:
                fallback_client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=clean_key)
                fallback_res = fallback_client.chat.completions.create(
                    model="openrouter/free",
                    messages=[{"role": "user", "content": prompt_text}],
                    stream=True
                )
                for chunk in fallback_res:
                    if chunk.choices and len(chunk.choices) > 0:
                        delta = chunk.choices[0].delta
                        if hasattr(delta, 'content') and delta.content:
                            yield delta.content
                return
            except Exception as ex:
                yield f"⚠️ OpenRouter 무료 연결 오류: {str(ex)}"
        else:
            yield f"⚠️ AI 호출 오류: {err_msg}"

# 단발성 AI 호출 (퀴즈 생성 및 채점용)
def call_ai_model_json(provider, model_name, api_key, prompt_text):
    if not api_key or not api_key.strip():
        return None, "API Key가 없습니다."

    clean_key = api_key.strip()
    target_model = model_name

    try:
        if "Groq" in provider:
            client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=clean_key)
        else:
            client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=clean_key)

        res = client.chat.completions.create(
            model=target_model,
            messages=[{"role": "user", "content": prompt_text}]
        )
        return res.choices[0].message.content, None
    except Exception as e:
        err_msg = str(e)
        if "OpenRouter" in provider or "404" in err_msg or "unavailable" in err_msg:
            try:
                fallback_client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=clean_key)
                res = fallback_client.chat.completions.create(
                    model="openrouter/free",
                    messages=[{"role": "user", "content": prompt_text}]
                )
                return res.choices[0].message.content, None
            except Exception as ex:
                return None, str(ex)
        return None, str(e)

# --- 4. Streamlit 기본 설정 ---
st.set_page_config(page_title="NovaMind - 초고속 맞춤 학습 스튜디오", page_icon="📓", layout="wide")
load_css("style.css")

# --- 5. 사이드바 ---
with st.sidebar:
    st.title("📓 NovaMind")
    st.caption("과목별 지식 스튜디오")
    st.divider()

    # 과목 선택
    st.subheader("📚 과목 라이브러리")
    notebook_list = get_notebooks()
    notebook_names = [nb[1] for nb in notebook_list]
    selected_nb_name = st.selectbox("공부할 과목 선택", notebook_names, key="selected_subject_sb")
    selected_nb_id = next(nb[0] for nb in notebook_list if nb[1] == selected_nb_name)

    with st.expander("➕ / 🗑️ 과목 추가 및 관리"):
        new_nb_input = st.text_input("새 과목 이름", key="new_subject_input")
        if st.button("새 과목 추가", use_container_width=True):
            if new_nb_input.strip():
                add_notebook(new_nb_input.strip())
                st.rerun()
        if len(notebook_list) > 1:
            if st.button("현재 과목 삭제", type="primary", use_container_width=True):
                delete_notebook(selected_nb_id)
                st.rerun()

    st.divider()

    # AI 모델 선택
    st.subheader("⚡ AI 모델 선택")
    provider = st.selectbox(
        "AI 제공사 선택", 
        ["OpenRouter (무료 고성능)", "Groq (초고속 무료 - 강력추천⚡)"], 
        key="provider_select_box"
    )

    if provider == "Groq (초고속 무료 - 강력추천⚡)":
        model_name = st.selectbox(
            "Groq 모델 선택", 
            [
                "llama-3.1-8b-instant",       # 🔥 0.3초 초고속 추천
                "llama-3.3-70b-versatile",
                "deepseek-r1-distill-llama-70b"
            ], 
            key="groq_model_sb"
        )
        if SECRET_GROQ_KEY:
            api_key = SECRET_GROQ_KEY
            st.caption("🔒 Groq API 키가 설정되어 있습니다.")
        else:
            api_key = st.text_input("Groq API Key (gsk_...)", type="password", key="groq_key_input")
    else:
        model_name = st.selectbox(
            "OpenRouter 모델 선택", 
            [
                "openrouter/free",                         # 🤖 만능 자동 무료 라우터
                "google/gemini-2.0-flash-exp:free",
                "meta-llama/llama-3.3-70b-instruct:free"
            ], 
            key="openrouter_model_sb"
        )
        if SECRET_OPENROUTER_KEY:
            api_key = SECRET_OPENROUTER_KEY
            st.caption("🔒 OpenRouter API 키가 설정되어 있습니다.")
        else:
            api_key = st.text_input("OpenRouter API Key (sk-or-v1-...)", type="password", key="openrouter_key_input")

    st.divider()

    if st.button("🧹 메모리 전체 초기화", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.success("초기화 완료!")
        st.rerun()

    st.divider()

    # 소스 업로드
    st.subheader(f"📂 [{selected_nb_name}] 소스 파일")
    uploaded_files = st.file_uploader(
        "파일 드래그 & 드롭",
        type=["pdf", "png", "jpg", "jpeg"],
        accept_multiple_files=True,
        key=f"uploader_{selected_nb_id}"
    )

    if uploaded_files:
        if st.button("📥 선택한 파일 적용 & 저장", use_container_width=True):
            source_db_payload = []
            with st.spinner("교재 분석 중..."):
                for f in uploaded_files:
                    if f.name.lower().endswith(".pdf"):
                        try:
                            reader = pypdf.PdfReader(f)
                            text = ""
                            for page in reader.pages:
                                text += page.extract_text() or ""
                            source_db_payload.append((f.name, len(reader.pages), text))
                        except:
                            source_db_payload.append((f.name, 0, "오류 파일"))
                    else:
                        source_db_payload.append((f.name, 1, "[이미지 소스]"))
                
                save_sources_to_db(selected_nb_id, source_db_payload)
                st.sidebar.success("저장 완료!")
                st.rerun()

    db_sources = load_sources_from_db(selected_nb_id)
    context_text = ""
    source_info_list = []

    for idx, src in enumerate(db_sources):
        fname, pcount, content = src
        context_text += f"\n\n--- [소스 {idx+1}: {fname}] ---\n" + content
        source_info_list.append(f"📄 {fname} ({pcount}p)")

    if source_info_list:
        st.divider()
        st.subheader("📌 저장된 소스 목록")
        for s in source_info_list:
            st.markdown(f'<div class="source-item">{s}</div>', unsafe_allow_html=True)

# --- 6. 메인 화면 ---
st.title(f"📖 [{selected_nb_name}] 학습 스튜디오")

if source_info_list:
    st.success(f"✅ 현재 학습 적용 중인 소스 ({len(source_info_list)}개)")
else:
    st.info("👈 왼쪽 사이드바에서 PDF 교재를 올려주세요.")

selected_step = st.radio(
    "학습 단계 진행",
    [
        "1단계: 소스 파악 & 입문자 AI 튜터",
        "2단계: 핵심 요약 & 지식 노트 정리",
        "3단계: 계단형 실전 테스트 & 오답 복습"
    ],
    horizontal=True
)

st.divider()

# ==========================================
# 📌 1단계: 소스 파악 & 입문자 AI 튜터
# ==========================================
if selected_step == "1단계: 소스 파악 & 입문자 AI 튜터":
    st.markdown('<div class="step-badge">STEP 1</div>', unsafe_allow_html=True)
    st.subheader("🌱 입문자를 위한 소스 오리엔테이션 & AI 튜터")

    with st.expander("💡 [처음 듣는 사람용] 이 과목/교재 3분 만에 한눈에 이해하기", expanded=True):
        if not context_text:
            st.write("사이드바에서 교재 소스 파일들을 올려주세요.")
        else:
            intro_key = f"intro_summary_{selected_nb_id}"

            if intro_key not in st.session_state:
                if st.button("✨ 입문자용 한눈에 요약/해석 생성하기"):
                    intro_prompt = f"""
                    너는 입문자를 위한 최고의 친절한 AI 튜터야.
                    아래 교재 소스 전체를 읽고 초보 학생이 단번에 이해할 수 있게 설명해줘.
                    1. 🎯 이 자료가 다루는 핵심 주제 (한 줄 요약)
                    2. 💡 초보자를 위한 핵심 개념 TOP 3 (쉬운 비유 포함)
                    3. 🔗 전체 교재/강의안의 스토리 흐름
                    4. ❓ 추천 질문 3가지

                    [교재 소스]: {context_text[:8000]}
                    """
                    res_text = st.write_stream(stream_ai_model(provider, model_name, api_key, intro_prompt))
                    st.session_state[intro_key] = res_text
                    st.rerun()
            else:
                st.markdown(st.session_state[intro_key])
                if st.button("🔄 요약 다시 생성하기"):
                    del st.session_state[intro_key]
                    st.rerun()

    st.write("---")

    st.markdown("### 💬 입문자 전용 AI 튜터 챗")
    chat_key = f"chat_messages_{selected_nb_id}"
    if chat_key not in st.session_state:
        st.session_state[chat_key] = []

    for msg in st.session_state[chat_key]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_q = st.chat_input("질문할 내용을 입력하세요...")
    if user_q:
        st.session_state[chat_key].append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)

        with st.chat_message("assistant"):
            prompt = f"""
            입문자 눈높이에 맞춰 일상적 비유를 활용해 쉽게 가르쳐주는 AI 튜터 'NovaMind'야.
            [교재 소스]: {context_text[:8000] if context_text else '없음'}
            [학생 질문]: {user_q}
            """
            ans = st.write_stream(stream_ai_model(provider, model_name, api_key, prompt))
            st.session_state[chat_key].append({"role": "assistant", "content": ans})

# ==========================================
# 📌 2단계: 핵심 요약 & 지식 노트 정리
# ==========================================
elif selected_step == "2단계: 핵심 요약 & 지식 노트 정리":
    st.markdown('<div class="step-badge">STEP 2</div>', unsafe_allow_html=True)
    st.subheader(f"📑 [{selected_nb_name}] 핵심 요약 및 연구 노트")

    col1, col2 = st.columns([1.2, 1])

    with col1:
        st.markdown('<div class="nb-card">', unsafe_allow_html=True)
        st.markdown("### ⚡ 원클릭 지식 가이드")
        
        btn_c1, btn_c2, btn_c3 = st.columns(3)
        with btn_c1:
            btn_brief = st.button("📋 전체 브리핑")
        with btn_c2:
            btn_terms = st.button("💡 용어 정리집")
        with btn_c3:
            btn_podcast = st.button("🎙️ 팟캐스트 대본")

        output_text = ""
        guide_title = ""

        if btn_brief:
            guide_title = "📋 전체 소스 종합 브리핑"
            output_text = st.write_stream(stream_ai_model(provider, model_name, api_key, f"핵심 요약 및 주요 개념 작성:\n{context_text[:8000]}"))
        elif btn_terms:
            guide_title = "💡 핵심 용어 정리집"
            output_text = st.write_stream(stream_ai_model(provider, model_name, api_key, f"주요 용어 5개 정의 작성:\n{context_text[:8000]}"))
        elif btn_podcast:
            guide_title = "🎙️ 팟캐스트 대담 대본"
            output_text = st.write_stream(stream_ai_model(provider, model_name, api_key, f"2인 라디오 대본 작성:\n{context_text[:8000]}"))

        if output_text:
            if st.button("💾 이 가이드를 내 노트로 저장"):
                save_studio_note(selected_nb_id, guide_title, output_text)
                st.success("노트에 저장되었습니다!")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="nb-card">', unsafe_allow_html=True)
        st.markdown(f"### 📚 [{selected_nb_name}] 보관 노트")
        saved_notes = get_saved_notes(selected_nb_id)
        if not saved_notes:
            st.caption("저장된 노트가 없습니다.")
        else:
            for note in saved_notes:
                n_id, n_date, n_title, n_content = note
                with st.expander(f"[{n_date[:10]}] {n_title}"):
                    st.markdown(n_content)
        st.markdown('</div>', unsafe_allow_html=True)

# ==========================================
# 📌 3단계: 계단형 실전 테스트 & 오답 복습 (주관식/객관식 통합)
# ==========================================
else:
    st.markdown('<div class="step-badge">STEP 3</div>', unsafe_allow_html=True)
    st.subheader(f"🎯 [{selected_nb_name}] 단계별 테스트 & 오답 노트")

    tab_test, tab_wrong = st.tabs(["📝 단계별 퀴즈 풀기", "❌ 내 과목 오답 노트"])

    with tab_test:
        st.markdown('<div class="nb-card">', unsafe_allow_html=True)
        
        q_col1, q_col2 = st.columns(2)
        with q_col1:
            difficulty = st.selectbox("난이도 선택", ["1단계 (기초 개념)", "2단계 (응용/심화)"])
        with q_col2:
            quiz_style = st.radio("문제 유형 선택", ["객관식 (4지선다)", "주관식 (단답형)"], horizontal=True)

        if st.button("🚀 맞춤 문제 출제하기"):
            if not context_text:
                st.error("소스 파일들을 올려주세요!")
            else:
                with st.spinner("문제 출제 중..."):
                    if "객관식" in quiz_style:
                        prompt = f"""
                        [{difficulty}] 수준의 객관식 4지선다 문제 1개를 JSON으로 출력해:
                        {{
                            "type": "mcq",
                            "question": "문제 내용",
                            "options": ["① 보기1", "② 보기2", "③ 보기3", "④ 보기4"],
                            "answer": "① 보기1"
                        }}
                        [소스]: {context_text[:8000]}
                        """
                    else:
                        prompt = f"""
                        [{difficulty}] 수준의 주관식 단답형 문제 1개를 JSON으로 출력해:
                        {{
                            "type": "short",
                            "question": "문제 내용",
                            "answer": "정답 단어"
                        }}
                        [소스]: {context_text[:8000]}
                        """

                    res, err = call_ai_model_json(provider, model_name, api_key, prompt)
                    if err:
                        st.error(err)
                    else:
                        try:
                            clean_res = res.replace("```json", "").replace("```", "").strip()
                            st.session_state[f"quiz_{selected_nb_id}"] = json.loads(clean_res)
                        except:
                            st.error("퀴즈 생성 실패. 다시 시도해 주세요.")

        quiz_key = f"quiz_{selected_nb_id}"
        if quiz_key in st.session_state:
            st.divider()
            q = st.session_state[quiz_key]
            st.markdown(f"### **Q. {q['question']}**")

            u_ans = ""
            if q.get("type") == "mcq" and "options" in q:
                u_ans = st.radio("정답을 선택하세요:", q["options"], key=f"radio_ans_{selected_nb_id}")
            else:
                u_ans = st.text_input("답안 입력:", key=f"ans_input_{selected_nb_id}")

            if st.button("✅ 채점 및 해설 보기"):
                eval_prompt = f"""
                문제: {q['question']}
                정답: {q['answer']}
                학생이 제출한 답: {u_ans}
                
                위 제출 답안이 정답인지 채점하고 JSON으로만 출력해:
                {{"is_correct": true 또는 false, "feedback": "상세한 해설 설명"}}
                """
                eval_res, err = call_ai_model_json(provider, model_name, api_key, eval_prompt)
                if err:
                    st.error(err)
                else:
                    try:
                        clean_eval = eval_res.replace("```json", "").replace("```", "").strip()
                        eval_json = json.loads(clean_eval)
                        is_corr = eval_json.get("is_correct", False)

                        if is_corr:
                            st.success(f"⭕ **정답입니다!**\n\n**해설:** {eval_json.get('feedback')}")
                        else:
                            st.error(f"❌ **틀렸습니다.**\n\n**정답:** {q['answer']}\n\n**해설:** {eval_json.get('feedback')}")

                        save_quiz_result(selected_nb_id, f"{selected_nb_name} ({difficulty})", q['question'], q['answer'], u_ans, is_corr)
                    except:
                        st.write(eval_res)
        st.markdown('</div>', unsafe_allow_html=True)

    with tab_wrong:
        st.subheader(f"📚 [{selected_nb_name}] 오답 노트")
        wrong_list = get_wrong_answers(selected_nb_id)
        if not wrong_list:
            st.info("틀린 문제가 없습니다.")
        else:
            for item in wrong_list:
                item_id, subj, q_text, correct_a, user_a = item
                with st.expander(f"📌 [{subj}] {q_text[:40]}..."):
                    st.write(f"**문제:** {q_text}")
                    st.write(f"**내가 적은 답:** :red[{user_a}]")
                    st.write(f"**정답:** :green[{correct_a}]")