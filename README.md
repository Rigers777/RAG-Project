# RAG Project

LTDS Assignment 2 - Modul University Vienna

## Project Overview

This project implements a local Retrieval-Augmented
Generation (RAG) system using LangChain, Ollama,
Llama 3.2, and ChromaDB.

## Project Components

- rag_system.py: Text-based RAG chatbot.
- pdf_chat.py: Local PDF chatbot.
- evaluation.py: RAG evaluation using DeepEval.
- evaluation_results.csv: Evaluation results.

## Technologies

- Python 3.11
- LangChain
- Ollama
- Llama 3.2
- ChromaDB
- DeepEval
- Nomic Embed Text

## Evaluation Results

- Test cases: 5
- Total evaluations: 15
- Passed evaluations: 12
- Execution errors: 0
- Average evaluation score: 81.81%
- Pass rate: 80%

## Limitations

The local evaluation model produced some inconsistent
scores and explanations. The results represent automated
evaluation scores rather than verified system accuracy.

## Running the Project

Start Ollama and install the required Python dependencies.

Use rag_env for the RAG applications:

python rag_system.py
python pdf_chat.py

Provide a local PDF at data/rag_survey.pdf for PDF chat.

Use eval_env for DeepEval:

python evaluation.py

## Author

Rigers Zypce
