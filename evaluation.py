
import os
import csv
from statistics import mean

os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "YES"

from deepeval.models import OllamaModel
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualRelevancyMetric
)

# 1. Configure the local evaluation model
model = OllamaModel(
    model="llama3.2:3b",
    base_url="http://localhost:11434",
    temperature=0
)

THRESHOLD = 0.7

# 2. Original retrieved text
rag = (
    "Retrieval-Augmented Generation (RAG) grounds the answers "
    "of a large language model in retrieved documents instead "
    "of relying only on the model's memory."
)

pipeline = (
    "The RAG pipeline consists of document chunking, embedding, "
    "retrieval, answer generation, and evaluation."
)

embeddings = (
    "Vector embeddings represent text as numerical vectors "
    "in a high-dimensional space. Semantically similar texts "
    "are located close to each other."
)

chroma = (
    "ChromaDB is a vector database that stores embeddings "
    "and retrieves relevant information using similarity search."
)

ontology = (
    "An ontology defines classes, attributes, and relationships "
    "within a specific domain."
)

knowledge_graph = (
    "Knowledge graphs represent entities and their relationships "
    "using subject, predicate, and object triples."
)

graph_rag = (
    "GraphRAG uses knowledge graphs to answer questions "
    "that require multiple relationships."
)

triad = (
    "The RAG Triad consists of contextual relevancy, "
    "faithfulness, and answer relevancy."
)

triad_details = (
    "Contextual relevancy measures whether the retrieved chunks "
    "are relevant to the question. Faithfulness measures whether "
    "the answer is supported by the retrieved context. "
    "Answer relevancy measures whether the answer addresses "
    "the question."
)

# 3. Define five real test cases
test_cases = [

    LLMTestCase(
        input="What is Retrieval-Augmented Generation?",
        actual_output=(
            "Retrieval-Augmented Generation (RAG) is a method "
            "that grounds the answers of a large language model "
            "in retrieved documents instead of relying only "
            "on the model's memory."
        ),
        retrieval_context=[
            rag, pipeline, embeddings, chroma,
            ontology, knowledge_graph, graph_rag
        ]
    ),

    LLMTestCase(
        input="What are the three components of the RAG Triad?",
        actual_output=(
            "The three components of the RAG Triad are:\n\n"
            "1. Contextual relevancy\n"
            "2. Faithfulness\n"
            "3. Answer relevancy"
        ),
        retrieval_context=[
            triad, rag, pipeline,
            ontology, knowledge_graph, graph_rag
        ]
    ),

    LLMTestCase(
        input="What is the role of ChromaDB in a RAG system?",
        actual_output=(
            "Based on the context, it appears that ChromaDB "
            "is used in a RAG system as a vector database "
            "that stores embeddings and retrieves relevant "
            "information using similarity search."
        ),
        retrieval_context=[
            triad, embeddings, chroma, rag, pipeline
        ]
    ),

    LLMTestCase(
        input=(
            "What is the difference between an ontology "
            "and a knowledge graph?"
        ),
        actual_output=(
            "I do not have enough information to provide a "
            "specific answer to the question. The context "
            "provides information about knowledge graphs, "
            "GraphRAG, and Retrieval-Augmented Generation (RAG), "
            "but it does not explicitly define the difference "
            "between an ontology and a knowledge graph."
        ),
        retrieval_context=[
            ontology, knowledge_graph, graph_rag,
            triad_details, rag, pipeline
        ]
    ),

    LLMTestCase(
        input="Who won the 2018 FIFA World Cup?",
        actual_output=(
            "I do not have enough information to answer the "
            "question. The context only discusses the RAG "
            "pipeline and its components, as well as knowledge "
            "graphs, but does not provide any information "
            "about the 2018 FIFA World Cup or its winner."
        ),
        retrieval_context=[
            rag, pipeline, triad,
            ontology, knowledge_graph, graph_rag
        ]
    )
]

# 4. Define evaluation metrics
metric_classes = [
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualRelevancyMetric
]

results = []

print("=" * 60)
print("EXTENDED RAG SYSTEM EVALUATION")
print("Framework: DeepEval")
print("Model: Llama 3.2")
print("Test cases:", len(test_cases))
print("Threshold:", THRESHOLD)
print("=" * 60)

# 5. Evaluate all test cases
for index, test_case in enumerate(test_cases, start=1):

    print("\n" + "=" * 60)
    print(f"TEST CASE {index}")
    print("Question:", test_case.input)
    print("Answer:", test_case.actual_output)

    for metric_class in metric_classes:

        metric = metric_class(
            threshold=THRESHOLD,
            model=model,
            include_reason=True,
            async_mode=False
        )

        metric_name = metric_class.__name__

        print("\nEvaluating:", metric_name)

        try:
            metric.measure(test_case)

            score = metric.score
            passed = metric.is_successful()

            print(f"Score: {score:.2f}")
            print("Passed:", passed)
            print("Reason:", metric.reason)

            results.append({
                "Test Case": index,
                "Question": test_case.input,
                "Metric": metric_name,
                "Score": score,
                "Passed": passed,
                "Reason": metric.reason
            })

        except Exception as error:

            print("Evaluation error:", error)

            results.append({
                "Test Case": index,
                "Question": test_case.input,
                "Metric": metric_name,
                "Score": None,
                "Passed": None,
                "Reason": str(error)
            })

# 6. Export results to CSV
filename = "evaluation_results.csv"

with open(filename, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "Test Case",
            "Question",
            "Metric",
            "Score",
            "Passed",
            "Reason"
        ]
    )

    writer.writeheader()
    writer.writerows(results)

# 7. Calculate average scores
print("\n" + "=" * 60)
print("FINAL EVALUATION SUMMARY")
print("=" * 60)

for metric_class in metric_classes:

    metric_name = metric_class.__name__

    scores = [
        row["Score"]
        for row in results
        if row["Metric"] == metric_name
        and row["Score"] is not None
    ]

    if scores:
        print(
            f"{metric_name}: {mean(scores):.2f} "
            f"({len(scores)}/5 completed)"
        )

valid_results = [
    row for row in results
    if row["Score"] is not None
]

passed_results = sum(
    row["Passed"] is True
    for row in valid_results
)

print("\nTotal evaluations:", len(results))
print("Completed evaluations:", len(valid_results))
print("Passed evaluations:", passed_results)
print("Errors:", len(results) - len(valid_results))

if valid_results:

    overall_score = mean(
        row["Score"] for row in valid_results
    )

    pass_rate = passed_results / len(valid_results) * 100

    print(f"Overall average score: {overall_score:.2f}")
    print(f"Pass rate: {pass_rate:.2f}%")

print("\nResults saved to:", filename)
print("=" * 60)
