"""Stable Module 3 handoff interfaces; model loading is lazy."""
from answering import context as format_evidence
from grounded_engine import rag_answer
_retriever=None
def retrieve(query,k=4):
 global _retriever
 if _retriever is None:
  from retrieval import Retriever
  _retriever=Retriever()
 return _retriever.retrieve(query,k)
