import sqlite3
from pathlib import Path
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.memory import InMemoryStore

from agent.schemas import TurnState
from agent.nodes import recall_memory, fetch_curriculum, diagnose_turn, teach_student, save_memory
from agent.settings import get_settings


def build_workflow() -> StateGraph:
    workflow = StateGraph(TurnState)

    workflow.add_node("recall_memory", recall_memory)
    workflow.add_node("fetch_curriculum", fetch_curriculum)
    workflow.add_node("diagnose_turn", diagnose_turn)
    workflow.add_node("teach_student", teach_student)
    workflow.add_node("save_memory", save_memory)

    # Parallel fan-out at the start of every turn to minimize latency
    workflow.add_edge(START, "recall_memory")
    workflow.add_edge(START, "fetch_curriculum")

    # Join both context sources before diagnosing the student's turn
    workflow.add_edge(["recall_memory", "fetch_curriculum"], "diagnose_turn")
    workflow.add_edge("diagnose_turn", "teach_student")
    workflow.add_edge("teach_student", "save_memory")
    workflow.add_edge("save_memory", END)

    return workflow


def get_tutor_app():
    """Compiles the graph with persistent SQLite checkpoints and BaseStore memory."""
    settings = get_settings()
    db_path = Path(settings.sqlite_checkpoint_db)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    store = InMemoryStore()

    return build_workflow().compile(checkpointer=checkpointer, store=store), store


# Entrypoint for `langgraph dev` (LangGraph Studio manages persistence automatically)
studio_graph = build_workflow().compile()
