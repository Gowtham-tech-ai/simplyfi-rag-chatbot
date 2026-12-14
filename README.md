SimplyFI – RAG-Based Dataset Chatbot

1. Project Overview

SimplyFI Dataset Chatbot is a Retrieval-Augmented Generation (RAG) application that answers user questions using information retrieved from a university FAQ dataset.

The application combines semantic search, keyword search and Large Language Model (LLM) generation to provide context-grounded answers.

If relevant information cannot be found in the dataset, the chatbot returns:

> I could not find this information in the provided dataset.

Dataset disclosure: This project uses a publicly available Saint Mary's University FAQ dataset because no company dataset was supplied. It is an academic demonstration dataset and is not an official SimplyFI dataset.

2. Key Features

- CSV dataset loading and preprocessing.
- Missing and duplicate record handling.
- Text document preparation with source IDs.
- Sentence Transformer embeddings.
- FAISS vector similarity search.
- BM25 keyword-based retrieval.
- Hybrid retrieval using weighted Reciprocal Rank Fusion.
- Groq LLM integration.
- Context-grounded answer generation.
- Fallback for unsupported questions.
- Streamlit chatbot interface.
- Conversation history.
- Retrieved source display and relevance scores.

3. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Dataset processing |
| Sentence Transformers | Text embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| FAISS | Vector similarity search |
| BM25 | Keyword-based retrieval |
| Groq API | LLM answer generation |
| GPT-OSS-120B | Selected Groq model |
| Streamlit | Web interface |
| NumPy | Numerical operations |

4. Project Architecture

User Question  
↓  
Query Tokenization and Embedding  
↓  
Hybrid Retrieval  
├── FAISS Semantic Search  
└── BM25 Keyword Search  
↓  
Weighted Reciprocal Rank Fusion  
↓  
Top-K Relevant Dataset Records  
↓  
Grounded LLM Prompt  
↓  
Groq Answer Generation  
↓  
Streamlit Chatbot Response

5. Project Structure

simplyfi-rag-chatbot/
│
├── app.py
├── requirements.txt
├── README.md
├── test_report.md
├── .gitignore
├── .env.example
│
├── data/
│   ├── faq_data_cleaned.csv
│   ├── cleaned_faq.csv
│   └── faq_embeddings.npy
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── document_builder.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── llm.py
│   └── test_llm.py
│
├── vector_store/
│   ├── faq.index
│   └── documents.json
│
└── screenshots/
    ├── 01_homepage.png
    ├── 02_answer.png
    ├── 03_paraphrased_question.png
    ├── 04_unsupported_question.png
    └── 05_retrieved_sources.png

The .env file contains private credentials and must never be uploaded to GitHub.

6. Dataset Information

- Dataset: SMU FAQ Dataset
- Institution: Saint Mary's University, Canada
- Format: CSV
- Original records: 250
- Columns: question, answer

The dataset is used to demonstrate university FAQ retrieval and question answering.

7. Installation Instructions

Step 1: Clone the repository

git clone https://github.com/Gowtham-tech-ai/simplyfi-rag-chatbot.git
cd simplyfi-rag-chatbot

Step 2: Create a virtual environment

Windows:

python -m venv venv
venv\Scripts\activate

Step 3: Install dependencies

pip install -r requirements.txt

Step 4: Configure the Groq API key

Create a .env file in the project root:

GROQ_API_KEY=your_groq_api_key

Replace the placeholder with your own Groq API key. Never commit this file.

8. Running the Application

After installing dependencies and configuring the environment:

streamlit run app.py

Open the local URL displayed by Streamlit, usually:

http://localhost:8501

The application loads the embedding model and persisted FAISS index, then builds the BM25 index for retrieval.

9. Sample Questions

| User Question | Expected Behaviour |
|---|---|
| Who receives a U-Pass at Saint Marys? | Retrieve U-Pass eligibility information |
| What kind of programs and events does residence have? | Retrieve residence programming information |
| What is the weather in Hyderabad today? | Return the exact fallback response |
| What is the SMU Academic Calendar? | Explain the academic calendar using dataset information |
| How early should I book a university campus tour? | Retrieve campus tour information |

The chatbot must not invent information that is absent from the retrieved context.

10. Grounding and Hallucination Prevention

The LLM receives the user's question and retrieved dataset records.

The generation instructions require the model to:

- Use only the supplied retrieved context.
- Avoid using general knowledge.
- Never invent missing facts.
- Return the required fallback when the context does not contain the answer.

The retrieval system also applies a relevance threshold and hybrid search to reduce irrelevant context.

11. Testing

The project is evaluated using:

- Factual questions.
- Paraphrased questions.
- Out-of-dataset questions.
- Retrieval relevance.
- Grounded answer quality.

Detailed test cases and actual results are documented in test_report.md.

12. Screenshots

Chatbot Homepage
![Chatbot Homepage](screenshots/01_homepage.png)

Factual Question and Answer
![Factual Answer](screenshots/02_answer.png)

Paraphrased Question
![Paraphrased Question](screenshots/03_paraphrased_question.png)

Unsupported Question and Fallback
![Unsupported Question](screenshots/04_unsupported_question.png)

Retrieved Sources and Relevance Scores
![Retrieved Sources](screenshots/05_retrieved_sources.png)

13. Limitations

- Answer quality depends on the coverage and quality of the supplied FAQ dataset.
- The dataset represents Saint Mary's University, Canada, not SimplyFI or an Indian university.
- Groq API access requires an internet connection and a valid API key.
- Retrieval scores are relevance indicators, not guarantees of factual correctness.
- The system may fail to retrieve information when a question is phrased very differently from the available records.
- The admission information in the dataset is not a complete admission eligibility checklist.

14. Future Enhancements

- Support CSV and JSON dataset uploads.
- Improve hybrid retrieval and relevance reranking.
- Add automated retrieval evaluation.
- Add more detailed source citations.
- Support additional LLM providers.
- Add a retrieval and answer quality dashboard.

15. Author

- Project: SimplyFI RAG-Based Dataset Chatbot
- Category: Artificial Intelligence / Generative AI
- Primary Language: Python
- Interface: Streamlit

GitHub Repository

https://github.com/Gowtham-tech-ai/simplyfi-rag-chatbot