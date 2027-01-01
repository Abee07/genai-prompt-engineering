# 💬🤖 ChattyAI — Agentic RAG & Multi-Turn AI Assistant

A modular, full-stack Generative AI application built with Python and Streamlit that combines multi-turn conversational memory, R-C-I-C prompt personas, Retrieval-Augmented Generation (RAG) over documents, autonomous tool-calling agents, and SQLite persistence.

Live Demo: View Deployed Application

Demo Video: Watch Walkthrough Video

# ✨ Key Features

• Autonomous ReAct Agent (agent.py & tools.py): Reasons step-by-step (Reason → Act → Observe → Respond) to invoke external Python tools, run exact calculations, and inspect execution traces in real time.

• Document RAG Pipeline (rag.py): Ingests PDFs and text documents from docs/, chunks content with overlap, generates vector embeddings, and grounds responses with source citations to prevent hallucinations.

• Persistent Multi-Turn Memory (database.py): Stores conversation threads, chat history, custom system instructions, and user theme preferences locally in SQLite (data/).

• Prompt Engineering Studio (prompts.py): Supports customizable R-C-I-C (Role, Context, Instruction, Constraints) system instructions and quick persona presets.

• Resilient LLM Gateway (llm.py & ai_service.py): Supports real-time token streaming, sliding-window token optimization, and structured retry/error handling across Groq and Gemini APIs.

## 🏗️ System Architecture

![System Architecture](assets/archdia.svg)

## 📂 Project Structure
![Project Structure](assets/projstru.svg)

## 🚀 Getting Started

### 1. Clone the Repository

bash
git clone https://github.com/[your-username]/ai-chat-app.git
cd ai-chat-app

### 2. Create a Virtual Environment & Install Dependencies

bash

python -m venv .venv

Windows:

.venv\Scripts\activate

Mac/Linux:

source .venv/bin/activate

pip install -r requirements.txt

### 3. Configure Environment Variables

Copy .env.example to .env and add your API key:

bash

cp .env.example .env

Inside .env:

env

GROQ_API_KEY="gsk_your_actual_groq_api_key_here"

Optional if using Gemini:

GEMINI_API_KEY="AIza_your_actual_gemini_api_key_here"


### 4. Run the Application

• Windows One-Click Launch: Double-click run_app.bat (or run .\run_app.bat in terminal).

• Standard Terminal Launch:bash

streamlit run app.py


## 🧪 Running Tests

Execute the automated test suite inside tests/ using pytest:

bash

pytest


## 🛠️ Tech Stack

• Frontend: Streamlit (Custom CSS Dark/Light Themes, Streaming Chat UI)

• Backend & Orchestration: Python 3.13, Custom ReAct Agent Loop, Function/Tool Calling

• RAG & Embeddings: Sentence-Transformers, Vector Similarity Search, PyPDF

• Database: SQLite3 (database.py)

• LLM Inference: Groq API / Google Gemini API (OpenAI-Compatible SDK)

• Testing: Pytest

👤 Author

Abhinaya A

[LinkedIn](https://www.linkedin.com/in/abhinaya-a-4353b4350/) • [GitHub](https://github.com/Abee07)
