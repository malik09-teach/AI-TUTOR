import json
import re
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore

from agent.schemas import DiagnosisOutput, StudentProfile, TurnState
from agent.providers import get_tutor_llm, get_router_llm, get_reranker, load_vector_store
from agent.prompts import BASE_TEACHER_PERSONA, STRATEGY_INSTRUCTIONS, DIAGNOSTIC_SYSTEM_PROMPT


def _profile_namespace(student_id: str) -> tuple[str, str]:
    return ("students", student_id)


def recall_memory(state: TurnState, config: RunnableConfig, *, store: BaseStore) -> dict:
    """Loads persistent StudentProfile from LangGraph BaseStore."""
    student_id = state.get("student_id", "default_student")
    item = store.get(_profile_namespace(student_id), "profile")
    if item and item.value:
        profile = StudentProfile(**item.value)
    else:
        profile = StudentProfile(student_id=student_id)
        store.put(_profile_namespace(student_id), "profile", profile.model_dump())
    return {"student_profile": profile.model_dump()}


def fetch_curriculum(state: TurnState) -> dict:
    """Retrieves top syllabus chunks and grades relevance via CrossEncoder."""
    vector_store = load_vector_store()
    if vector_store is None:
        return {"curriculum_context": "No external syllabus indexed yet; teach from first principles.", "curriculum_relevant": False}

    last_user_msg = next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        "",
    )
    query = f"{state.get('current_topic', '')}: {last_user_msg}".strip()
    docs = vector_store.similarity_search(query, k=4)
    if not docs:
        return {"curriculum_context": "", "curriculum_relevant": False}

    reranker = get_reranker()
    pairs = [[query, d.page_content] for d in docs]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    top_chunks = [doc.page_content for score, doc in ranked[:2] if score > 0.2]

    if not top_chunks:
        return {
            "curriculum_context": "Question goes beyond indexed syllabus; reason carefully from basic principles.",
            "curriculum_relevant": False,
        }
    return {"curriculum_context": "\n\n---\n\n".join(top_chunks), "curriculum_relevant": True}


def diagnose_turn(state: TurnState) -> dict:
    """Classifies misconception type, confusion level, and next teaching strategy."""
    router_llm = get_router_llm()
    recent_history = "\n".join(
        f"{m.type.upper()}: {m.content}" for m in state["messages"][-6:]
    )
    prompt = (
        f"Topic: {state.get('current_topic', 'General')}\n"
        f"Student Profile: {json.dumps(state.get('student_profile', {}))}\n"
        f"Recent Conversation:\n{recent_history}"
    )

    response = router_llm.invoke([
        SystemMessage(content=DIAGNOSTIC_SYSTEM_PROMPT),
        HumanMessage(content=prompt),
    ])

    raw_text = response.content if isinstance(response.content, str) else str(response.content)
    match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    try:
        parsed = DiagnosisOutput.model_validate_json(match.group(0)) if match else DiagnosisOutput(
            error_type="none", confusion_level=2, chosen_strategy="socratic_hint"
        )
    except Exception:
        parsed = DiagnosisOutput(error_type="none", confusion_level=2, chosen_strategy="socratic_hint")

    return {"diagnosis": parsed.model_dump()}


def teach_student(state: TurnState) -> dict:
    """Generates the adaptive, Socratic teacher response."""
    tutor_llm = get_tutor_llm()
    diagnosis = state.get("diagnosis", {})
    profile = state.get("student_profile", {})
    strategy_key = diagnosis.get("chosen_strategy", "socratic_hint")
    strategy_block = STRATEGY_INSTRUCTIONS.get(strategy_key, STRATEGY_INSTRUCTIONS["socratic_hint"])

    system_prompt = (
        f"{BASE_TEACHER_PERSONA}\n\n"
        f"{strategy_block}\n\n"
        f"ACTIVE TOPIC: {state.get('current_topic', 'General')}\n"
        f"STUDENT MEMORY:\n"
        f"- Active struggles: {profile.get('active_struggles', [])}\n"
        f"- Mastered topics: {profile.get('mastered_topics', [])}\n"
        f"- Preferred analogies/interests: {profile.get('preferred_analogies', [])}\n\n"
        f"CURRICULUM REFERENCE:\n{state.get('curriculum_context', '')}"
    )

    reply = tutor_llm.invoke([SystemMessage(content=system_prompt), *state["messages"][-10:]])
    return {"messages": [reply]}


def save_memory(state: TurnState, config: RunnableConfig, *, store: BaseStore) -> dict:
    """Updates persistent student struggles, mastered topics, and analogy preferences."""
    student_id = state.get("student_id", "default_student")
    profile = StudentProfile(**state.get("student_profile", {"student_id": student_id}))
    diagnosis = state.get("diagnosis", {})

    misconception = diagnosis.get("detected_misconception")
    if misconception and misconception not in profile.active_struggles:
        profile.active_struggles = (profile.active_struggles + [misconception])[-8:]

    mastered = diagnosis.get("mastered_concept")
    if mastered:
        if mastered not in profile.mastered_topics:
            profile.mastered_topics.append(mastered)
        # Prune resolved struggles matching the mastered concept
        profile.active_struggles = [
            s for s in profile.active_struggles if mastered.lower() not in s.lower()
        ]

    interest = diagnosis.get("detected_interest")
    if interest and interest not in profile.preferred_analogies:
        profile.preferred_analogies = (profile.preferred_analogies + [interest])[-5:]

    profile.preferred_strategy = diagnosis.get("chosen_strategy", profile.preferred_strategy)
    store.put(_profile_namespace(student_id), "profile", profile.model_dump())

    return {"student_profile": profile.model_dump()}
