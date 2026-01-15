# Diarization API

## Introduction

The Diarization API is a Flask-based web service designed to process audio files for extracting and isolating patient speech in medical conversations. It leverages an external Whisper engine for transcription and speaker diarization, combined with AI-powered patient identification using Ollama models, enabling intelligent audio analysis and processing.

## Features

- **Intelligent Patient Detection**: Uses AI (Ollama models) to automatically identify the patient speaker from conversation transcripts, with manual override options.
- **Audio Processing Modes**: Two processing modes - 'cut' to extract only patient speech segments, or 'silence' to mute non-patient speakers while preserving original timing.
- **Flexible Output**: Returns processed audio as WAV files or JSON responses with base64-encoded audio and metadata.
- **Whisper Integration**: Connects seamlessly with external Whisper engines for transcription and speaker diarization.
- **Health Monitoring**: Comprehensive health check endpoint providing status of all integrated services.
- **Production Ready**: Supports Gunicorn for production deployment and Docker containerization.

## Installation

1. Clone the repository or navigate to the `diarization-api` directory.
2. Install the required Python dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Ensure the Whisper engine is running and accessible via the configured URL.

## Usage

To run the API locally:

1. Set the `WHISPER_URL` environment variable to the URL of your Whisper engine.
2. Start the Flask application:
   ```
   python diarization_api.py
   ```
   Or use Gunicorn for production:
   ```
   gunicorn --bind 0.0.0.0:2021 --workers 2 --timeout 300 diarization_api:app
   ```

The API will be available at `http://localhost:2021`.

## API Endpoints

### Health Check
- **Route**: `/health`
- **Method**: `GET`
- **Description**: Checks if the API is online and returns the status of integrated services.
- **Response**:
  ```json
  {
    "status": "api_online",
    "whisper_url": "http://whisper-gpu-core:8000",
    "ollama_url": "http://host.docker.internal:11434",
    "model": "qwen2.5:7b-instruct"
  }
  ```

### Extract Patient
- **Route**: `/extract_patient`
- **Method**: `POST`
- **Description**: Processes an audio file to extract or isolate the patient's speech using AI-powered speaker identification and audio processing.
- **Parameters**:
  - `audio` (file, required): The audio file to process (WAV format recommended).
  - `processing_mode` (string, optional): Processing mode - `cut` (extract patient segments) or `silence` (mute non-patient speakers). Default: `cut`.
  - `return_json` (boolean, optional): If `true`, returns JSON with metadata and base64 audio. Default: `false`.
  - `patient_speaker` (string, optional): Manual override for patient speaker ID (e.g., "SPEAKER_01").
  - `num_speakers` (integer, optional): Expected number of speakers for Whisper diarization.
- **Response**:
  - If `return_json` is `false`: Downloads a WAV file with the processed audio.
  - If `return_json` is `true`:
    ```json
    {
      "status": "success",
      "patient_id": "SPEAKER_01",
      "ai_model_used": "qwen2.5:7b-instruct",
      "segments": [
        {
          "start": 0.0,
          "end": 2.5,
          "text": "Hello, doctor.",
          "speaker": "SPEAKER_00"
        },
        {
          "start": 3.0,
          "end": 5.0,
          "text": "How are you feeling today?",
          "speaker": "SPEAKER_01"
        }
      ],
      "audio_base64": "UklGRnoGAABXQVZFZm10IBAAAAABAAEA..."
    }
    ```

## AI Workflow

The Diarization API employs an intelligent workflow to process audio files and extract patient speech:

1. **Audio Upload & Validation**: Accepts WAV audio files and validates input parameters.

2. **Whisper Transcription**: Sends the audio to the external Whisper engine for transcription and speaker diarization, receiving timestamped segments with speaker labels and text.

3. **Patient Speaker Detection**:
   - **Manual Override**: If `patient_speaker` is provided, uses that directly.
   - **AI Detection**: Queries Ollama with the first 25 conversation turns to identify the patient speaker based on conversation context.
   - **Fallback**: Defaults to "SPEAKER_01" if AI detection fails.

4. **Audio Processing**:
   - **Cut Mode**: Concatenates all audio segments belonging to the identified patient speaker.
   - **Silence Mode**: Creates a mask to preserve original timing while silencing non-patient speakers.

5. **Response Generation**: Returns processed audio as WAV download or JSON with metadata, segments, and base64-encoded audio.

This workflow ensures accurate patient speech isolation in medical conversations, combining advanced speech recognition with AI reasoning.

## Dependencies

The API requires the following Python packages (install with `pip install -r requirements.txt`):

- `flask==3.0.0`: Lightweight web framework for API endpoints.
- `requests==2.31.0`: HTTP client for communicating with Whisper and Ollama services.
- `gunicorn==21.2.0`: Production WSGI server for handling concurrent requests.
- `numpy==1.26.0`: Fundamental package for numerical computing and array operations.
- `soundfile==0.12.1`: Library for reading and writing audio files.
- `librosa==0.10.1`: Audio analysis library for loading, processing, and manipulating audio signals.

**External Dependencies:**
- Whisper Engine: For transcription and speaker diarization (configured via `WHISPER_URL`).
- Ollama: For AI-powered patient speaker identification (configured via `OLLAMA_URL` and `OLLAMA_MODEL`).

## Deployment

### Prerequisites

- Docker and Docker Compose installed
- External Whisper engine service running and accessible
- Ollama service running with the specified model (e.g., `qwen2.5:7b-instruct`)

### Using Docker

1. Build the Docker image:
   ```bash
   docker build -t diarization-api .
   ```
2. Run the container with required environment variables:
   ```bash
   docker run -p 2021:2021 \
     -e WHISPER_URL=http://your-whisper-engine-url \
     -e OLLAMA_URL=http://host.docker.internal:11434 \
     -e OLLAMA_MODEL=qwen2.5:7b-instruct \
     --add-host host.docker.internal:host-gateway \
     --network ai-network \
     diarization-api
   ```

### Using Docker Compose

1. Ensure the `ai-network` exists (create with `docker network create ai-network` if needed).
2. Configure environment variables in `docker-compose.yml` or override them:
   ```bash
   export WHISPER_URL=http://your-whisper-engine-url
   export OLLAMA_URL=http://host.docker.internal:11434
   export OLLAMA_MODEL=qwen2.5:7b-instruct
   ```
3. Start the service:
   ```bash
   docker-compose up --build
   ```

The API will be available at `http://localhost:2021`. The container uses Gunicorn with 2 workers and a 300-second timeout to handle audio processing workloads.

## Configuration

The API is configured via environment variables:

- **WHISPER_URL**: URL of the external Whisper engine for transcription and diarization (default: `http://whisper-gpu-core:8000`).
- **OLLAMA_URL**: URL of the Ollama service for AI patient detection (default: `http://host.docker.internal:11434`).
- **OLLAMA_MODEL**: Ollama model to use for patient identification (default: `qwen2.5:7b-instruct`).
- **Port**: The API server runs on port `2021` by default.

## Contributing

Contributions are welcome. Please submit issues or pull requests for improvements.

## License

This project is licensed under the MIT License.