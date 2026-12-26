# Generative AI Engineering: 6-Module Hands-On Portfolio

A structured collection of Google Colab notebooks, Python applications, and live deployments covering end-to-end Generative AI engineering—from LLM fundamentals and prompt engineering to conversational apps, RAG systems, autonomous AI agents, and a full-stack capstone project.

## Repository Curriculum & Deliverables

**Module 1**
	Generative AI Foundations	Tokenization (tiktoken), 1M+ context windows ("Needle in a Haystack"), Transformer self-attention, hallucination/bias stress-testing, & model benchmarking.	Colab Notebook
	
**Module 2**
	Prompt Engineering & AI Productivity	Zero-Shot vs. Few-Shot, R-C-I-C framework, strict JSON schemas, automated prompt testing reports, & reusable AIProductivityToolkit class.	
 Colab Notebook • LinkedIn Post
 
**Module 3**
	LLM APIs & Application Development	API authentication & env variables, multi-turn chat history (system/user/assistant), token/cost optimization, structured error handling, & AI Chat App with basic UI.	Colab / Code • Live Website • LinkedIn Post
	
**Module 4**
	RAG, Embeddings & Vector Databases	Hallucination mitigation via RAG, text embeddings, semantic similarity, document chunking, vector DB indexing, & end-to-end "Chat With Your Documents" Q&A pipeline.	Colab / Code • LinkedIn Post
	
**Module 5**
	AI Agents, Tools & Automation	Chatbots vs. autonomous agents, function/tool calling with external APIs & databases, agent memory/state management, safety guardrails, & ReAct agent workflow.	Colab / Code • LinkedIn Post
	
**Module 6**
	GenAI Capstone Project	End-to-end custom GenAI assistant integrating LLM APIs, Prompt Engineering, RAG, Tools, and Agents with architecture diagram, demo video, & live deployment.	Capstone Repo • Live Website • Demo Video

**Repository Structure**
```text
genai-engineering-portfolio/
├── README.md                               # Project overview, curriculum & findings
├── module1.ipynb                           # Module 1: Generative AI Foundations
├── module2.ipynb                           # Module 2: Prompt Engineering & AI Productivity
├── module3.ipynb                           # Module 3: LLM APIs & Application Development
├── module4.ipynb                           # Module 4: RAG, Embeddings & Vector Databases
├── module5.ipynb                           # Module 5: AI Agents, Tools & Automation
└── module6_capstone.ipynb                  # Module 6: GenAI Capstone Project
```
**System Architecture Reference**

(End-to-end request lifecycle: UI Layer → Input Guardrails → Orchestration & Memory → Vector DB / RAG Retrieval → Foundation Model Inference → Output Guardrails & LLMOps)

**Completed Module Highlights**

**Module 1: Generative AI Foundations**

• Tokenization Economics: Benchmarked English, Tamil, and Python syntax using tiktoken, demonstrating higher token-per-character ratios for non-English scripts and code.

• Hallucination & Safety Testing: Mitigated false-premise fabrications using strict system instructions and temperature=0.0.

• Model Trade-offs: Evaluated latency vs. reasoning depth across lightweight (20B / Flash) and flagship (120B / Pro) models, inspecting internal reasoning traces.

**Module 2: Prompt Engineering & AI Productivity**

• Structured Outputs: Enforced 100% parseable JSON responses (response_format={"type": "json_object"}) for meeting action-item extraction, multi-label ticket classification, and synthetic data generation.

• Automated Prompt Evaluation: Built parameterized prompt templates tested against golden datasets (including prompt-injection and out-of-domain edge cases) tracking accuracy and latency.

• AI Productivity Toolkit (ai_toolkit.py): Encapsulated four reusable workflows into a Python class: executive note summarization, workplace email drafting, XYZ-formula resume bullet optimization, and code/research assistance.

**Quickstart & Setup**

**1. Clone the Repository**

git clone https://github.com/Abee07/genai-engineering-portfolio.git
cd genai-engineering-portfolio

**2. Install Dependencies**

pip install google-genai groq tiktoken streamlit

**3. Configure Environment Variables**

Create a .env file locally (or use Google Colab Secrets):
GEMINI_API_KEY="your_google_ai_studio_key"
GROQ_API_KEY="your_groq_cloud_key"

**Tech Stack**

• Languages & Environments: Python 3, Google Colab, Jupyter Notebook

• LLM SDKs & APIs: Google Gen AI SDK (google-genai), Groq Python SDK (groq)

• Models Evaluated: Gemini Flash/Lite series, Open-Weight GPT-OSS (20B & 120B), Gemma

• Application & RAG Stack: Streamlit / Gradio (UI), Vector Embeddings, Tool/Function Calling

**Author**

Abhinaya A

[LinkedIn](https://www.linkedin.com/in/abhinaya-a-4353b4350/) • [GitHub](https://github.com/Abee07)
