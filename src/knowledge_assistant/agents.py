from typing import Any, Dict, List

from .rag import DocumentKnowledgeBase


class PlannerAgent:
    def plan(self, query: str) -> Dict[str, Any]:
        return {
            "goal": "Find grounded evidence",
            "query": query,
        }


class RetrieverAgent:
    def retrieve(self, kb: DocumentKnowledgeBase, query: str, top_k: int = 6) -> List[Dict[str, Any]]:
        return kb.search(query, top_k=top_k)


class ReasonerAgent:
    def reason(self, kb: DocumentKnowledgeBase, query: str, context: List[Dict[str, Any]]) -> str:
        return kb.generate_answer(query, context)


class ValidatorAgent:
    def validate(self, answer: str, context: List[Dict[str, Any]]) -> str:
        if not context:
            return "No relevant evidence was found."

        if not answer or len(answer.strip()) < 20:
            return "The answer is too short to be reliable. Please refine the question."

        return answer


class AgenticRAGOrchestrator:
    def __init__(self, kb: DocumentKnowledgeBase):
        self.kb = kb
        self.planner = PlannerAgent()
        self.retriever = RetrieverAgent()
        self.reasoner = ReasonerAgent()
        self.validator = ValidatorAgent()

    def answer(self, query: str) -> str:
        self.planner.plan(query)
        context = self.retriever.retrieve(self.kb, query, top_k=6)
        answer = self.reasoner.reason(self.kb, query, context)
        return self.validator.validate(answer, context)