# 🚀 Cosmic RAG: NASA Mission Intelligence Chat System

An AI-powered **Retrieval-Augmented Generation (RAG)** system that answers questions about historical NASA missions using semantic search and large language models.

The system processes mission transcripts from **Apollo 11**, **Apollo 13**, and the **Challenger disaster**, retrieves relevant mission context using **ChromaDB vector search**, and generates grounded responses using **OpenAI GPT models**.

Responses are evaluated in real time using **RAGAS metrics** (Faithfulness and Answer Relevancy) alongside traditional NLP metrics such as **Precision** and **BLEU**.

This project demonstrates a complete **end-to-end RAG architecture**, including document processing, embedding pipelines, vector retrieval, LLM integration, evaluation frameworks, and an interactive Streamlit interface.

---

# 🧠 System Architecture

User Question  
↓  
Semantic Retrieval (ChromaDB)  
↓  
Context Construction  
↓  
OpenAI GPT Response Generation  
↓  
Answer Evaluation (RAGAS + NLP Metrics)  
↓  
Streamlit Chat Interface  

---

# ⚙️ Technologies Used

- **Python**
- **OpenAI GPT**
- **ChromaDB**
- **RAGAS**
- **Streamlit**
- **NLTK**
- **HuggingFace Datasets**

---

# 📁 Project Structure


cosmic-rag-nasa-mission-chat/

chat.py
embedding_pipeline.py
rag_client.py
llm_client.py
ragas_evaluator.py

evaluation_dataset.txt
requirements.txt
README.md

data_text/
apollo11/
apollo13/
challenger/


---

# 🚀 Running the Application

## 1️⃣ Install dependencies

```bash
pip install -r requirements.txt
2️⃣ Generate embeddings

This step processes NASA mission documents and creates the ChromaDB vector database.

python embedding_pipeline.py
3️⃣ Launch the chat interface
streamlit run chat.py

Then open the browser link shown in the terminal.

💬 Example Questions

Try asking questions such as:

Who was the first person to walk on the Moon?

What caused the Apollo 13 oxygen tank explosion?

What led to the Challenger disaster?

What were the objectives of Apollo 11?

What problems did Apollo 13 encounter?

📊 Evaluation Metrics

The system evaluates generated responses using:

RAGAS Metrics

Answer Relevancy

Faithfulness

Traditional NLP Metrics

Precision

BLEU

These metrics help measure how well the answer matches the retrieved context and expected responses.

📚 Dataset

The dataset contains NASA mission documents covering:

Apollo 11 Mission

Apollo 13 Mission

Challenger Disaster Investigation

Documents are processed into text chunks and converted into embeddings for semantic retrieval.

🎯 Project Purpose

This project demonstrates how to build a production-style Retrieval-Augmented Generation system, including:

Document embedding pipelines

Vector database retrieval

Context-aware LLM responses

Evaluation frameworks for AI answers

Interactive AI interfaces

🧑‍💻 Author

Developed as part of the Udacity Generative AI Nanodegree (Bertelsmann Scholarship Program).


---

### After pasting it

Do this:

1. Save `README.md`
2. Go to GitHub
3. Click **Commit changes**

Then reply **done that**.
