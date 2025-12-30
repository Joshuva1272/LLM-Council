import streamlit as st
from council import run_council

st.set_page_config(page_title="LLM Council (Free Tier)", layout="wide")

st.title("🧠 The LLM Council (Free Tier)")
st.caption("Groq + Gemini + Hugging Face → Peer review → Chairman synthesis")

with st.sidebar:
    st.markdown("### How it works")
    st.markdown(
        "1) 3 models answer independently\n"
        "2) They critique each other\n"
        "3) Chairman synthesizes the best final response"
    )
    st.markdown("---")
    st.markdown("Tip: Keep prompts clear to reduce cost and errors.")

prompt = st.text_area(
    "Your prompt",
    placeholder="E.g., Write Python code for K-Means clustering and explain it.",
    height=160,
)

run_btn = st.button("Run Council", type="primary", disabled=not prompt.strip())

if run_btn:
    with st.spinner("Council is working..."):
        try:
            answers, critiques, final = run_council(prompt)
        except Exception as e:
            st.error(f"Error: {e}")
            st.stop()

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Stage 1 — Drafts")
        for k, ans in answers.items():
            with st.expander(k, expanded=False):
                st.write(ans)

    with col2:
        st.subheader("Stage 2 — Peer Reviews")
        for k, crit_list in critiques.items():
            with st.expander(f"Critiques for {k}", expanded=False):
                for i, c in enumerate(crit_list, start=1):
                    st.markdown(f"**Review {i}:**")
                    st.write(c)

    st.subheader("Stage 3 — Chairman Final Answer")
    st.success(final)
