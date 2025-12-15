# Diarization API

## Introduction

The Diarization API is a Flask-based web service designed to process audio files for extracting and isolating patient speech. It leverages an external Whisper engine for transcription and diarization tasks, enabling efficient audio analysis in medical or conversational contexts.

## Features

- **Audio Processing**: Supports extraction of patient speech from audio files.
- **Flexible Output**: Returns processed audio as WAV files or JSON with base64-encoded audio.
- **Integration**: Connects seamlessly with a Whisper engine for advanced speech processing.
- **Health Monitoring**: Includes a health check endpoint for service availability.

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
- **Description**: Checks if the API is online and returns the Whisper engine URL.
- **Response**:
  ```json
  {
    "status": "healthy",
    "whisper_engine_url": "http://example-whisper-url"
  }
  ```

### Extract Patient
- **Route**: `/extract_patient`
- **Method**: `POST`
- **Description**: Processes an audio file to extract or isolate the patient's speech.
- **Parameters**:
  - `audio` (file, required): The audio file to process.
  - `processing_mode` (string, optional): Processing mode, either `cut` or `silence`. Default: `cut`.
  - `return_json` (boolean, optional): If `true`, returns JSON with base64 audio. Default: `false`.
  - `patient_speaker` (string, optional): Manual speaker identification.
  - `num_speakers` (integer, optional): Number of speakers for the Whisper engine.
- **Response**:
  - If `return_json` is `false`: Downloads a WAV file.
  - If `return_json` is `true`:
    ```json
    {
      "status": "success",
      "patient_id": "example_id",
      "mode": "cut",
      "segments": [...],
      "audio_base64": "base64_encoded_audio"
    }
    ```

## Dependencies

The following Python packages are required:

- `flask==3.0.0`: Web framework for building the API.
- `requests==2.31.0`: For HTTP requests to the Whisper engine.
- `gunicorn==21.2.0`: Production WSGI server.
- `numpy==1.26.0`: For numerical computations.
- `soundfile==0.12.1`: For audio file I/O.
- `librosa==0.10.1`: For audio analysis and processing.

Install them using `pip install -r requirements.txt`.

## Deployment

### Using Docker

1. Build the Docker image:
   ```
   docker build -t diarization-api .
   ```
2. Run the container:
   ```
   docker run -p 2021:2021 -e WHISPER_URL=http://your-whisper-url diarization-api
   ```

### Using Docker Compose

1. Ensure `docker-compose.yml` is configured with the correct `WHISPER_URL`.
2. Start the service:
   ```
   docker-compose up --build
   ```

The service will be available on port `2021` and connected to the `ai-network`.

## Configuration

- **WHISPER_URL**: Environment variable pointing to the Whisper engine URL.
- **Port**: The API runs on port `2021` by default.

## Contributing

Contributions are welcome. Please submit issues or pull requests for improvements.

## License

This project is licensed under the MIT License.