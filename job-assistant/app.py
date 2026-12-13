import streamlit as st
from langchain_ollama import ChatOllama
from pypdf import PdfReader

from agents import build_graph

st.title("Multi-Agent AI Job Assistant")

model = st.sidebar.text_input("Ollama model", "llama3.2")
file = st.file_uploader("Resume (PDF)", type="pdf")
jd = st.text_area("Job description", height=200)

if st.button("Analyze", disabled=not (file and jd.strip())):
    resume = "\n".join(page.extract_text() or "" for page in PdfReader(file).pages)
    if not resume.strip():
        st.error("This PDF has no readable text.")
        st.stop()
    try:
        llm = ChatOllama(model=model, temperature=0, num_ctx=8192)
        with st.spinner("Agents are working..."):
            result = build_graph(llm).invoke({"resume": resume, "job_description": jd})
    except Exception as e:
        st.error(f"Could not run. Is Ollama running and the model pulled? ({e})")
        st.stop()

    st.metric("Skill match", f"{result['score']}%")
    st.write("**Matched:**", ", ".join(result["matched"]) or "None")
    st.write("**Missing:**", ", ".join(result["missing"]) or "None")
    st.subheader("Cover letter")
    if not result["approved"]:
        st.warning("Reviewer did not approve. Check every claim: " + result["feedback"])
    st.write(result["cover_letter"])
    st.subheader("Interview preparation")
    st.write(result["interview_questions"])
