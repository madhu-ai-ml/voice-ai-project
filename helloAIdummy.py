from langchain.llms.base import LLM
from langchain.prompts import PromptTemplate
from langgraph.graph import StateGraph, END

# Shared state
class State(dict):
    question: str
    answer: str

# Dummy LLM
class DummyLLM(LLM):
    def _call(self, prompt: str, stop=None):
        return f"Dummy answer to: {prompt}"

    @property
    def _identifying_params(self):
        return {}

    @property
    def _llm_type(self):
        return "dummy"

llm = DummyLLM()
prompt = PromptTemplate(template="Answer in one sentence: {question}", input_variables=["question"])

# Compose Runnable pipeline
pipeline = prompt | llm

# Node that uses the pipeline
def answer_question(state: State):
    state["answer"] = pipeline.invoke({"question": state["question"]})
    return state

workflow = StateGraph(State)
workflow.add_node("answer", answer_question)
workflow.set_entry_point("answer")
workflow.add_edge("answer", END)

app = workflow.compile()

result = app.invoke({"question": "What is the relationship between LangChain and LangGraph?"})
print(result["answer"])