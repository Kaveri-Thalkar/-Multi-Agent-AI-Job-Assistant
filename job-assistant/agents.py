"""Multi-agent job assistant built with LangGraph.

resume_agent -> jd_agent -> match_agent -> [writer_agent -> reviewer_agent (loop)]
                                        -> [interview_agent]
"""
from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel

MAX_DRAFTS = 2


class Skills(BaseModel):
    skills: list[str]


class Review(BaseModel):
    approved: bool
    feedback: str


class State(TypedDict, total=False):
    resume: str
    job_description: str
    resume_skills: list[str]
    jd_skills: list[str]
    matched: list[str]
    missing: list[str]
    score: int
    cover_letter: str
    approved: bool
    feedback: str
    drafts: int
    interview_questions: str


def build_graph(llm):
    def extract(text: str) -> list[str]:
        prompt = ("List the technical skills named in the text below. "
                  "Use short names and do not add skills that are not written.\n\n" + text)
        return llm.with_structured_output(Skills).invoke(prompt).skills

    def resume_agent(state: State):
        return {"resume_skills": extract(state["resume"])}

    def jd_agent(state: State):
        return {"jd_skills": extract(state["job_description"])}

    def match_agent(state: State):
        # Plain Python, so the score is repeatable and easy to explain.
        have = {s.strip().lower() for s in state["resume_skills"]}
        need = {s.strip().lower(): s for s in state["jd_skills"]}
        matched = [name for key, name in need.items() if key in have]
        missing = [name for key, name in need.items() if key not in have]
        score = round(100 * len(matched) / len(need)) if need else 0
        return {"matched": matched, "missing": missing, "score": score}

    def writer_agent(state: State):
        prompt = (
            "Write a cover letter under 200 words. Use ONLY facts from the resume. "
            "Never claim these missing skills: " + ", ".join(state["missing"]) +
            f"\n\nRESUME:\n{state['resume']}\n\nJOB:\n{state['job_description']}"
        )
        if state.get("feedback"):
            prompt += (f"\n\nPREVIOUS DRAFT:\n{state['cover_letter']}"
                       f"\n\nFix this: {state['feedback']}")
        return {"cover_letter": llm.invoke(prompt).content,
                "drafts": state.get("drafts", 0) + 1}

    def reviewer_agent(state: State):
        prompt = (
            "Check the cover letter against the resume. Approve only if every claim "
            "is supported by the resume. Otherwise say what to fix.\n\n"
            f"RESUME:\n{state['resume']}\n\nLETTER:\n{state['cover_letter']}"
        )
        review = llm.with_structured_output(Review).invoke(prompt)
        return {"approved": review.approved, "feedback": review.feedback}

    def interview_agent(state: State):
        prompt = (
            "Give 6 interview questions for this job, each with a one-line hint. "
            f"Matched skills: {state['matched']}. Missing skills: {state['missing']}."
            f"\n\nJOB:\n{state['job_description']}"
        )
        return {"interview_questions": llm.invoke(prompt).content}

    def after_review(state: State):
        if state["approved"] or state["drafts"] >= MAX_DRAFTS:
            return END
        return "writer_agent"

    graph = StateGraph(State)
    for node in (resume_agent, jd_agent, match_agent, writer_agent,
                 reviewer_agent, interview_agent):
        graph.add_node(node.__name__, node)

    graph.add_edge(START, "resume_agent")
    graph.add_edge("resume_agent", "jd_agent")
    graph.add_edge("jd_agent", "match_agent")
    graph.add_edge("match_agent", "writer_agent")    # runs in parallel
    graph.add_edge("match_agent", "interview_agent") # runs in parallel
    graph.add_edge("writer_agent", "reviewer_agent")
    graph.add_conditional_edges("reviewer_agent", after_review, ["writer_agent", END])
    graph.add_edge("interview_agent", END)
    return graph.compile()
