# RAG-Based AI Teaching Assistant

A Python-based Retrieval-Augmented Generation (RAG) application that helps learners find relevant explanations in recorded video lessons. It converts lesson videos into timestamped transcripts, creates semantic embeddings, retrieves the most relevant transcript segments for a question, and uses a locally running LLM to generate an answer with lesson and timestamp guidance.

## How it works

### 1. Prepare lesson videos
Place course video files inside `videos/`.

### 2. Extract audio
`src/video_to_mp3.py` uses FFmpeg (through Python's `subprocess` module) to convert each video into an MP3 file. The lesson number and title are retained in the generated filename under `audios/`.

### 3. Generate timestamped transcripts
`src/mp3_to_json.py` uses OpenAI Whisper Large-v2 to process the audio. The current script sets the source language to Hindi and the task to translation. It saves transcript text and individual segments, including start/end times, lesson number and title, as JSON files in `jsons/`.

### 4. Create embeddings
`src/preprocess_json.py` sends transcript segment text to the local Ollama embedding endpoint using the `bge-m3` model. It adds an embedding and chunk ID to each segment, creates a Pandas DataFrame, and saves it locally as `embeddings.joblib`.

### 5. Ask questions
`src/process_incoming.py` accepts a question in the terminal, creates a BGE-M3 embedding for it, and calculates cosine similarity against stored transcript embeddings using scikit-learn. It selects the five most similar segments and sends their text and lesson metadata to the Llama 3.2 model through Ollama. The answer is printed and saved to `response.txt`.

## Project structure

```text
RAG-AI-Teaching-Assistant/
├── videos/                     # Add source lesson videos here
│   └── .gitkeep
├── audios/                     # Generated MP3 files (not committed)
│   └── .gitkeep
├── jsons/                      # Generated timestamped transcripts (not committed)
│   └── .gitkeep
├── src/
│   ├── video_to_mp3.py         # Video-to-audio conversion
│   ├── mp3_to_json.py          # Whisper transcription
│   ├── preprocess_json.py      # BGE-M3 embeddings and Joblib storage
│   └── process_incoming.py     # Similarity retrieval and LLM response
├── examples/
│   ├── prompt_example.txt      # Example generated prompt
│   └── sample_response.txt     # Example model response
├── requirements.txt
├── .gitignore
└── README.md
```

## Technology stack

- **Language:** Python
- **Video/audio conversion:** FFmpeg
- **Speech recognition:** OpenAI Whisper Large-v2
- **Embedding model:** BGE-M3 via Ollama's local embedding API
- **Language model:** Llama 3.2 via Ollama's local generation API
- **Retrieval:** Cosine similarity using scikit-learn (top-five segment selection)
- **Data processing:** Pandas and NumPy
- **Local persistence:** JSON and Joblib

## Setup

### Prerequisites

1. Python 3.9+ (a compatible Python environment for the installed Whisper/PyTorch versions).
2. FFmpeg installed and available on your system PATH.
3. Ollama installed and running locally.

Pull the models used by the scripts:

```bash
ollama pull bge-m3
ollama pull llama3.2
```

### Install Python dependencies

```bash
pip install -r requirements.txt
```

## Run the project

Run commands from the repository root so the relative input/output folders resolve correctly.

```bash
python src/video_to_mp3.py
python src/mp3_to_json.py
python src/preprocess_json.py
python src/process_incoming.py
```

Run the steps in order. The first Whisper run may download the Large-v2 model. Keep the Ollama service running before creating embeddings or asking questions.

## Notes and limitations

- The current implementation is a local command-line workflow.
- Embeddings are stored in a Joblib-serialized Pandas DataFrame; the code does not currently use a dedicated vector database such as FAISS or ChromaDB.
- The supplied implementation does not include a web UI, FastAPI service, cloud deployment, or LangChain orchestration.
- The prompt is tailored to a web-development course and currently instructs the model to answer questions related to that course. Update the prompt logic in `src/process_incoming.py` when adapting it to another course.
- Video, audio, transcript and embedding files are generated locally and are excluded from Git by default. Do not upload copyrighted course videos or other content unless you have permission.

## Future improvements

Potential extensions include a web interface, clickable lesson/timestamp references, configurable retrieval settings, multilingual support, and retrieval-quality evaluation using a prepared question-and-answer test set.
