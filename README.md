# BookExpert

BookExpert is a production-style AI Document Q&A Bot built with Retrieval Augmented Generation (RAG). It indexes PDF, DOCX, and TXT documents into ChromaDB, retrieves the most relevant chunks for a user question, and asks Gemini to answer only from the retrieved context with source citations.

## Features

- PDF, DOCX, and TXT ingestion from the `data/` folder
- Upload-and-index workflow inside the Streamlit app
- Page-level metadata extraction with source, page, chunk ID, and timestamp
- Smart recursive chunking with 1000 character chunks and 200 character overlap
- Gemini embeddings with `models/gemini-embedding-001` by default and compatibility fallback for `text-embedding-004`
- Persistent local ChromaDB vector store at `./db`
- Duplicate indexing prevention through stable chunk IDs
- Top-k retrieval with relevance filtering
- Gemini grounded answer generation
- Inline source citations with file and page numbers
- Dark and light theme toggle
- Dashboard metrics for documents, chunks, collection, embeddings, and LLM model
- Query history, recent questions, chunk viewer, source chips, download answer button, re-index button, and error notifications

## Architecture

```mermaid
flowchart LR

A[PDF / DOCX Documents]
--> B[Document Extraction]

B --> C[Smart Chunking]

C --> D[Gemini Embeddings]

D --> E[ChromaDB Vector Store]

F[User Question]
--> G[Query Embedding]

G --> E

E --> H[Top-K Retrieval]

H --> I[Prompt Construction]

I --> J[Gemini 2.5 Flash]

J --> K[Grounded Answer]

K --> L[Source Citations]
```

## Tech Stack

- Python 3.11+
- Streamlit
- Google Gemini 2.5 Flash
- Gemini `models/gemini-embedding-001`
- ChromaDB
- pypdf
- python-docx
- python-dotenv
- tqdm

## Folder Structure

```text
document-qa-bot/
|-- .env
|-- .env.example
|-- .gitignore
|-- README.md
|-- requirements.txt
|-- runtime.txt
|-- data/
|   |-- business_doc.pdf
|   |-- science_paper.pdf
|   `-- factsheet.docx
|-- db/
`-- src/
    |-- __init__.py
    |-- config.py
    |-- ingest.py
    |-- query.py
    `-- main.py
```

## Installation

```bash
cd document-qa-bot
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux, activate the environment with:

```bash
source venv/bin/activate
```

## Environment Setup

Create your local environment file from the example:

```bash
copy .env.example .env
```

Then add your Gemini API key:

```env
GEMINI_API_KEY=your-real-api-key
GEMINI_GENERATION_MODEL=gemini-2.5-flash
GEMINI_EMBEDDING_MODEL=models/gemini-embedding-001
```

## Running Ingestion

Place PDF, DOCX, or TXT files in `data/`, then run:

```bash
python src/ingest.py
```

The pipeline extracts document text, creates chunks, embeds them with Gemini, and persists them in `db/`.

## Running Application

```bash
streamlit run src/main.py
```

The app opens a premium dashboard where you can upload documents, index the data folder, ask questions, inspect retrieved chunks, and download answers.

## Screenshots Section

Add screenshots of the Streamlit dashboard after running the app:

- Dashboard and document library
- Question answering panel
- Source citations and retrieved chunk viewer
- Dark mode and light mode

## Deployment Instructions

### Streamlit Community Cloud

1. Push this project to a public GitHub repository.
2. Create a new Streamlit app from the repository.
3. Set the main file path to `src/main.py`.
4. Add this to Streamlit secrets:

```toml
GEMINI_API_KEY = "your-real-api-key"
GEMINI_GENERATION_MODEL = "gemini-2.5-flash"
GEMINI_EMBEDDING_MODEL = "models/gemini-embedding-001"
```

5. Deploy and index your documents from the app.

The deployed app does not require a committed `.env` file. It reads Streamlit secrets first in production and local environment variables during local development.

`runtime.txt` asks Streamlit Cloud to use Python 3.11, which is the safest runtime for this ChromaDB and Streamlit stack.

### Local or VM Deployment

```bash
pip install -r requirements.txt
streamlit run src/main.py --server.port 8501 --server.address 0.0.0.0
```

Use a process manager such as systemd, Docker, or a managed platform for production hosting.

## Hallucination Prevention Strategy

BookExpert uses a strict grounding prompt that tells Gemini to use only retrieved context. If the retrieved chunks do not contain the answer, the model is instructed to respond with: `I cannot find the answer in the provided documents.`

The retrieval layer filters low-relevance chunks before prompt construction, keeping the model focused on document evidence instead of general knowledge.

## Citation System

Every extracted page carries metadata:

```json
{
  "source": "business_doc.pdf",
  "page": 1,
  "chunk_id": "business_doc-1-0-...",
  "timestamp": "2026-06-19T00:00:00+00:00"
}
```

Retrieved chunks are formatted with file and page labels, and Gemini is instructed to cite facts inline:

```text
Revenue increased by 14%. (Source: annual_report.pdf, Page 12)
```

## Challenges Solved

- Persistent vector storage avoids repeated embedding costs.
- Stable chunk IDs prevent duplicate indexing.
- Page metadata makes answers auditable.
- Relevance filtering reduces noisy context.
- Modular ingestion and query classes keep the app maintainable.
- Streamlit UI includes production-facing states for empty data, errors, loading, history, and re-indexing.

## Future Improvements

- Add user authentication for private document libraries.
- Add background indexing jobs for large uploads.
- Add hybrid keyword plus vector search.
- Add OCR for scanned PDFs.
- Add answer evaluation metrics and citation confidence scoring.
- Add Docker and CI workflows.

## Author

Developed by Adarsh Bhoja  
Email: [adarshboja70@gmail.com](mailto:adarshboja70@gmail.com)  
Phone: 7013650721  
AI Engineering Internship Assignment
