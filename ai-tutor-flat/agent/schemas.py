# Schemas placeholder
# Define TurnState and StudentMemory models here
from typing import Annotated, Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


StrategyType = Literal[
    "socratic_hint",
    "analogy",
    "worked_example",
    "clarify",
    "bridge_back",
]


class DiagnosisOutput(BaseModel):
    """Structured diagnostic assessment of a student's latest turn."""

    error_type: Literal["none", "careless_slip", "conceptual_misconception", "ambiguous", "off_topic"] = Field(
        description="Nature of the student's response or confusion."
    )
    confusion_level: int = Field(
        ge=1, le=5, description="1 = confident & accurate, 5 = completely stuck or frustrated."
    )
    chosen_strategy: StrategyType = Field(
        description="Best pedagogical move for the next response."
    )
    detected_misconception: str | None = Field(
        default=None, description="Short description of any conceptual error to record in memory."
    )
    mastered_concept: str | None = Field(
        default=None, description="Concept the student just demonstrated clear mastery of."
    )
    detected_interest: str | None = Field(
        default=None, description="Any hobby, metaphor, or analogy preference mentioned (e.g., gaming, cooking)."
    )


class StudentProfile(BaseModel):
    """Persistent cross-session memory stored in LangGraph BaseStore."""

    student_id: str
    active_struggles: list[str] = Field(default_factory=list)
    mastered_topics: list[str] = Field(default_factory=list)
    preferred_analogies: list[str] = Field(default_factory=list)
    preferred_strategy: StrategyType = "socratic_hint"


class TurnState(TypedDict):
    """Short-term graph state tracked across a tutoring session."""

    messages: Annotated[list[AnyMessage], add_messages]
    student_id: str
    current_topic: str
    student_profile: dict
    curriculum_context: str
    curriculum_relevant: bool
    diagnosis: dict