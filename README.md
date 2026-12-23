
# VideoBot AI — Smart Video AI Assistant

VideoBot AI is an AI-powered application that converts videos and audio into meaningful insights. It uses transcription, summarization, and Retrieval-Augmented Generation (RAG) to help users understand video content and ask questions about it.

## Features

- YouTube video URL and local audio/video upload
- Automatic speech transcription
- English-language transcript and summaries
- AI-powered video summarization
- Extraction of key decisions, action items, and open questions
- RAG-based chatbot to ask questions about video content
- Downloadable analysis and chat results
- Interactive Streamlit interface
- Local LLM support using Ollama

## Tech Stack

- Python
- Streamlit
- Faster-Whisper
- LangChain
- Ollama
- Qwen 2.5 (3B)
- ChromaDB
- Hugging Face Embeddings

## Project Structure

```text
VideoBot-AI/
├── app.py
├── main.py
├── style.css
├── requirements.txt
├── core/
├── utils/
├── .gitignore
└── README.md
```

## Local Setup

1. Clone the repository:

   ```bash
   git clone YOUR_GITHUB_REPOSITORY_URL
   ```

2. Open the project folder:

   ```bash
   cd YOUR_PROJECT_FOLDER
   ```

3. Create a virtual environment:

   ```bash
   python -m venv .venv
   ```

4. Activate it on Windows:

   ```bash
   .venv\Scripts\activate
   ```

5. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

6. Install and start Ollama, then download the required model:

   ```bash
   ollama pull qwen2.5:3b
   ```

7. Run the application:

   ```bash
   streamlit run app.py
   ```

## Note

VideoBot AI currently uses local AI models and local processing. Running the application requires the necessary dependencies, Ollama, and FFmpeg.

## Author

Developed as an AI-focused project using Python, LLMs, and RAG.
