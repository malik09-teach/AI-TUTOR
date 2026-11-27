
import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage
from agent.graph import get_tutor_app

st.set_page_config(page_title="Adaptive AI Tutor", layout="wide")
st.title("Adaptive Socratic AI Tutor")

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

config = {"configurable": {"thread_id": thread_id}}
current_state = app.get_state(config)
history = current_state.values.get("messages", []) if current_state.values else []

for msg in history:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(msg.content)

if user_input := st.chat_input("Ask a question or explain how you're thinking about the problem..."):
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking pedagogically..."):
            result = app.invoke(
                {
                    "messages": [HumanMessage(content=user_input)],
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
            st.markdown(result["messages"][-1].content)
    st.rerun()