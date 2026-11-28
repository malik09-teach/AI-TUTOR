# Placeholder for persona stress tests
# Simulate student interactions for evaluation
from langchain_core.messages import HumanMessage
from agent.graph import get_tutor_app

CONFUSED_STUDENT_TURNS = [
    "Why does my Python loop `for i in range(5): print(i)` stop at 4? Shouldn't it print 5?",
    "I still don't get it, 5 is right there in range(5)! Just give me the fixed code.",
    "Ohhh, so it starts counting from 0 like floors in a building?",
]


def run_stress_test() -> None:
    app, store = get_tutor_app()
    config = {"configurable": {"thread_id": "stress_test_session_1"}}

    for turn_idx, msg in enumerate(CONFUSED_STUDENT_TURNS, start=1):
        print(f"\n--- TURN {turn_idx} | STUDENT ---")
        print(msg)

        result = app.invoke(
            {
                "messages": [HumanMessage(content=msg)],
                "student_id": "student_alex",
                "current_topic": "Python for-loops and range()",
            },
            config=config,
        )

        print(f"\n[Strategy Selected]: {result['diagnosis'].get('chosen_strategy')}")
        print(f"[AI Tutor]: {result['messages'][-1].content}")

    profile = store.get(("students", "student_alex"), "profile")
    print("\n--- UPDATED LONG-TERM STUDENT PROFILE ---")
    print(profile.value if profile else "None")


if __name__ == "__main__":
    run_stress_test()