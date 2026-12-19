from pathlib import Path
import streamlit as st
from agent.graph import get_tutor_app
from agent.nodes import _get_msg_role, _get_msg_text

st.set_page_config(page_title="Adaptive AI Tutor", layout="wide")
st.title("Adaptive Socratic AI Tutor")

PRD_PATH = Path(__file__).parent / "docs" / "PRD.pdf"

if "tutor_bundle" not in st.session_state:
    st.session_state.tutor_bundle = get_tutor_app()

app, store = st.session_state.tutor_bundle

with st.sidebar:
    st.header("Session Controls")
    student_id = st.text_input("Student ID", value="student_01")
    thread_id = st.text_input("Session Thread ID", value="session_01")
    topic = st.text_input("Current Topic", value="Python Loops & Iteration")

    st.divider()
    st.subheader("Long-Term Student Memory")
    profile_item = store.get(("students", student_id), "profile")
    if profile_item:
        st.json(profile_item.value)
    else:
        st.caption("No profile saved yet. Start chatting!")

section = st.segmented_control(
    "Section",
    ["Tutor Chat", "Other"],
    default="Tutor Chat",
    label_visibility="collapsed",
)

if section == "Other":
    st.subheader("Product Requirements Document (PRD)")
    if PRD_PATH.exists():
        pdf_bytes = PRD_PATH.read_bytes()
        st.download_button(
            label="Download PRD (PDF)",
            data=pdf_bytes,
            file_name="Adaptive_AI_Tutor_PRD.pdf",
            mime="application/pdf",
        )
        st.pdf(pdf_bytes, height=750)
    else:
        st.warning(f"PRD PDF not found at `{PRD_PATH}`.")
else:
    config = {"configurable": {"thread_id": thread_id}}
    current_state = app.get_state(config)
    history = current_state.values.get("messages", []) if current_state.values else []

    for msg in history:
        role = _get_msg_role(msg)
        with st.chat_message(role):
            st.markdown(_get_msg_text(msg))

    if user_input := st.chat_input("Ask a question or explain how you're thinking about the problem..."):
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Thinking pedagogically..."):
                result = app.invoke(
                    {
                        "messages": [{"role": "user", "content": user_input}],
                        "student_id": student_id,
                        "current_topic": topic,
                    },
                    config=config,
                )
                diag = result.get("diagnosis", {})
                st.caption(
                    f"Strategy: `{diag.get('chosen_strategy')}` | "
                    f"Confusion: `{diag.get('confusion_level')}/5` | "
                    f"Error type: `{diag.get('error_type')}`"
                )
                st.markdown(_get_msg_text(result["messages"][-1]))
        st.rerun()