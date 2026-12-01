# 🤖 AI-Powered PDF RAG Chatbot

An AI-powered PDF Question Answering Chatbot built using **Google Gemini API, Retrieval-Augmented Generation (RAG), LangChain, ChromaDB, and Streamlit**.

This application allows users to upload PDF documents and ask questions based on their content. It retrieves relevant information from the uploaded documents and generates contextual answers using Google's Gemini model.

## 🚀 Features

- 📄 Upload and process PDF documents.
- 💬 Ask questions directly from uploaded PDFs.
- 🧠 Uses Retrieval-Augmented Generation (RAG).
- 🔍 Retrieves relevant document chunks using vector search.
- 🤖 Generates intelligent responses using Google Gemini API.
- 📚 Uses ChromaDB for vector storage.
- 🌐 Interactive user interface built with Streamlit.

## 🛠️ Technologies Used

- Python
- Google Gemini API
- LangChain
- PyPDFLoader
- RecursiveCharacterTextSplitter
- Gemini Embeddings
- ChromaDB
- Streamlit
- Python-dotenv

## ⚙️ How It Works

1. **PDF Upload:** User uploads a PDF document.
2. **Text Extraction:** Extracts text from the PDF using PyPDFLoader.
3. **Text Chunking:** Splits extracted text into smaller chunks.
4. **Embeddings:** Converts text chunks into vector embeddings using Gemini Embeddings.
5. **Vector Storage:** Stores embeddings in ChromaDB.
6. **Retrieval:** Retrieves relevant chunks according to the user's question.
7. **Answer Generation:** Gemini generates a contextual response using the retrieved information.

## 📂 Project Structure

```text
RAG-PDF-Chatbot/
│
├── app.py
├── requirements.txt
├── .env
├── README.md
│
└── uploaded_documents/
```

## 📦 Installation

**1. Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

**2. Navigate to the project folder**

```bash
cd RAG-PDF-Chatbot
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Configure Gemini API Key**

Create a `.env` file in the project directory:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Never share or upload your actual API key to GitHub.

**5. Run the application**

```bash
streamlit run app.py
```

## 🔑 API Configuration

This project uses the Google Gemini API for:
- Text generation
- Text embeddings

You need a valid Gemini API key to run the application.

Get your API key from [Google AI Studio](https://aistudio.google.com/).

## 🎯 Project Objective

The main objective of this project is to demonstrate how Retrieval-Augmented Generation (RAG) can be used to build intelligent document-based question-answering systems.

Instead of relying only on general knowledge, the chatbot retrieves relevant information from uploaded documents to provide context-aware responses.

## 👨‍💻 Author

**Zubair Younas**

Aspiring AI/ML Engineer | Python | Machine Learning | Deep Learning | Generative AI | RAG

