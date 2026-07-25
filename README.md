# Enterprise AI Knowledge Assistant

A Streamlit-based document question answering app that uses Retrieval-Augmented Generation (RAG) and a small agentic workflow to answer questions from uploaded enterprise documents.

## Features

- Upload PDF, TXT, CSV, and Excel files
- Extract and chunk document content
- Store embeddings in ChromaDB
- Retrieve relevant context for user questions
- Generate grounded answers using OpenAI (when configured)
- Keep a simple chat history for previous questions and answers

## Project Structure

- `app.py` – Streamlit web application entry point
- `src/knowledge_assistant/ingestion.py` – Document parsing and chunking
- `src/knowledge_assistant/rag.py` – Embedding, retrieval, reranking, and answer generation
- `src/knowledge_assistant/agents.py` – Planner, retriever, reasoner, and validator agents

## Setup

### 1. Create and activate a Conda environment

```bash
conda create -n aiasistant python=3.10 -y
conda activate aiasistant
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Create a `.env` file in the project root with values like:

```env
OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=gpt-4o-mini
OLLAMA_BASE_URL=http://localhost:11434
```

### 4. Verify your OpenAI API key (recommended)

Before running the app, verify that your key works in the same environment:

```bash
python -c "import os; from openai import OpenAI; c=OpenAI(api_key=os.getenv('OPENAI_API_KEY')); r=c.chat.completions.create(model='gpt-4o-mini', messages=[{'role':'user','content':'hello'}], temperature=0); print(r.choices[0].message.content)"
```

If this command fails with a credential error, the key is not loaded in the current shell.

## Run the App

From the project root, run:

```bash
streamlit run app.py
```

The app will open in your browser.

## Using the App

1. Set a valid `OPENAI_API_KEY` in `.env`.
2. Start the app with `streamlit run app.py`.
3. Enter your email in the sidebar if you want persistent history.
4. Upload one or more documents.
5. Click **Ingest documents**.
6. Ask questions using text input or voice input.
7. Click **Answer** to generate grounded responses.
8. Review retrieved context and previous chat history in the app.

Behavior with and without OpenAI:

- With valid OpenAI key: app uses OpenAI chat completion for better quality answers.
- Without key or on API failure: app falls back to summary-style response from retrieved chunks.

## OpenAI Key Considerations

- Never hardcode your API key in source files.
- Do not commit `.env` with real credentials to version control.
- Use separate keys for development and production when possible.
- Monitor usage and cost in your OpenAI dashboard.
- If deploying, configure secrets through the hosting platform secret manager.

## Limitations

- Retrieval quality depends on chunking and embedding relevance.
- Answers can be incomplete if relevant chunks are not retrieved.
- OCR-heavy or scanned PDFs may produce weak extracted text.
- Fallback mode (without OpenAI) is less fluent and less detailed.
- Current design is single-process local Streamlit and not optimized for high concurrency.

## Challenges Faced During Development

- Environment setup issues (Streamlit command not recognized before activating the correct Conda environment).
- API key loading confusion between `.env` and shell session variables.
- Retrieval noise due to duplicate or weakly relevant chunks.
- Need to reset/rebuild `.chroma` after major ingestion/chunking logic changes.
- Styling and UX iterations to balance readability, visual comfort, and functional clarity.

## Architecture Overview

The app follows a lightweight RAG pipeline:

1. **Ingestion**: uploaded files are read, converted to text, and split into chunks.
2. **Embedding & Storage**: document chunks are converted into embeddings and stored in ChromaDB.
3. **Retrieval**: the user query is embedded and compared with stored chunks to find the most relevant context.
4. **Reasoning**: the retrieved context is passed to an LLM-based answer generator to produce a grounded response.
5. **Agent Layer**: a simple orchestrator coordinates planning, retrieval, reasoning, and validation.

## Notes

- If no OpenAI key is available, the app can still fall back to a basic summary based on retrieved chunks.
- For best results, make sure your documents are readable text and use clear, specific questions.
