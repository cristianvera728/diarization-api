import os
import io
import logging
import tempfile
import base64
import requests
import re
import numpy as np
import soundfile as sf
import librosa
from flask import Flask, request, jsonify, send_file
import traceback

# --- CONFIGURACIÓN ---
app = Flask(__name__)

# Configuración de Logging para ver qué pasa en la consola
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("DiarizationAPI")

# Variables de Entorno (Definidas en docker-compose.yml)
WHISPER_URL = os.environ.get("WHISPER_URL", "http://whisper-gpu-core:8000")
# Usamos host.docker.internal para salir del contenedor y llegar a tu Linux
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://host.docker.internal:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b-instruct")

# --- LÓGICA DE INTELIGENCIA ARTIFICIAL ---

def ask_ollama_who_is_patient(segments):
    """
    Envía los primeros turnos de la conversación a Ollama para que identifique al paciente.
    """
    # 1. Preprocesar: Crear un guion legible (limitado a los primeros 25 turnos para velocidad)
    conversation_text = ""
    transcript_preview = segments[:25]
    
    unique_speakers = set()
    for seg in transcript_preview:
        speaker = seg.get('speaker', 'UNKNOWN')
        text = seg.get('text', '').strip()
        unique_speakers.add(speaker)
        conversation_text += f"{speaker}: {text}\n"

    # Si solo hay un hablante, no gastamos tiempo en IA
    if len(unique_speakers) == 1:
        return list(unique_speakers)[0]

    # 2. Prompt para el modelo (Qwen/Llama)
    system_prompt = (
        "You are a medical data analyst. You will receive a transcript of a conversation between a doctor and a patient. "
        "Your goal is to identify which Speaker ID represents the PATIENT."
    )
    
    user_prompt = (
        f"Analyze the following conversation:\n\n"
        f"{conversation_text}\n\n"
        f"Who is the patient? Return ONLY the Speaker ID (e.g., 'SPEAKER_00' or 'SPEAKER_01'). "
        f"Do not explain. Do not write a sentence. Just the ID."
    )

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "stream": False,
        "temperature": 0.1 # Temperatura baja para respuestas precisas
    }

    try:
        logger.info(f"🧠 Consultando a Ollama ({OLLAMA_MODEL})...")
        # Timeout corto (30s) porque Ollama debería ser rápido con GPUs
        response = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=30)
        
        if response.status_code == 200:
            result = response.json()
            content = result.get("message", {}).get("content", "").strip()
            
            # Buscamos patrones como "SPEAKER_01" usando Regex por seguridad
            match = re.search(r"SPEAKER_\d+", content)
            if match:
                detected_id = match.group(0)
                logger.info(f"💡 IA decidió: El paciente es {detected_id}")
                return detected_id
            else:
                logger.warning(f"⚠️ IA respondió algo inesperado: '{content}'.")
        else:
            logger.error(f"❌ Error Ollama {response.status_code}: {response.text}")

    except Exception as e:
        logger.error(f"❌ Excepción conectando a Ollama: {e}")

    return None # Si falla, devolvemos None

def detect_patient_speaker(segments, manual_speaker=None):
    """Decide quién es el paciente basándose en manual > IA > Default"""
    # 1. Prioridad manual (si el usuario lo fuerza)
    if manual_speaker:
        logger.info(f"Modo Manual: Usando {manual_speaker}")
        return manual_speaker
    
    # 2. Intentar con IA
    ai_choice = ask_ollama_who_is_patient(segments)
    if ai_choice:
        return ai_choice
    
    # 3. Fallback (Por defecto SPEAKER_01 si todo falla)
    logger.warning("⚠️ Fallback activado: Usando SPEAKER_01 por defecto.")
    return "SPEAKER_01"

# --- ENDPOINTS API ---

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "api_online", 
        "whisper_url": WHISPER_URL,
        "ollama_url": OLLAMA_URL,
        "model": OLLAMA_MODEL
    }), 200

@app.route('/extract_patient', methods=['POST'])
def extract_patient():
    input_path = None
    
    # Validación básica
    if 'audio' not in request.files:
        return jsonify({"error": "No audio file"}), 400

    file = request.files['audio']
    
    # Parámetros opcionales
    processing_mode = request.form.get('processing_mode', 'cut') 
    return_json = request.form.get('return_json', 'false').lower() == 'true'
    manual_speaker = request.form.get('patient_speaker', None)
    num_speakers = request.form.get('num_speakers', None)

    logger.info(f"🔄 Procesando nuevo audio. Modo: {processing_mode}")

    try:
        # Guardar audio temporalmente
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_in:
            input_path = temp_in.name
            file.save(input_path)

        # 1. ENVIAR A WHISPER (GPU)
        logger.info(f"📡 Enviando a transcribir a: {WHISPER_URL}")
        with open(input_path, 'rb') as f_upload:
            files_payload = {'file': f_upload}
            data_payload = {'num_speakers': num_speakers} if num_speakers else {}
            
            try:
                # Timeout alto (10 min) porque Whisper tarda con audios largos
                response = requests.post(
                    f"{WHISPER_URL}/transcribe", 
                    files=files_payload, 
                    data=data_payload, 
                    timeout=600
                )
            except requests.exceptions.ConnectionError:
                return jsonify({"error": "No se pudo conectar con Whisper Engine"}), 503

        if response.status_code != 200:
            return jsonify({"error": "Fallo en Whisper Engine", "details": response.text}), 500

        whisper_data = response.json()
        segments = whisper_data.get("segments", [])
        
        # 2. DETECCIÓN INTELIGENTE (OLLAMA)
        target_speaker = detect_patient_speaker(segments, manual_speaker)
        logger.info(f"🎯 OBJETIVO FINAL: Procesar audio para {target_speaker}")

        # 3. PROCESAMIENTO DE AUDIO (Librosa/Numpy)
        # Cargamos el audio original
        audio_np, sr = librosa.load(input_path, sr=None)
        processed_audio = None

        if processing_mode == 'cut':
            # MODO RECORTE: Juntar solo los trozos del paciente
            pieces = []
            for seg in segments:
                if seg.get("speaker") == target_speaker:
                    start = int(seg["start"] * sr)
                    end = int(seg["end"] * sr)
                    # Comprobación de límites para evitar errores
                    start = max(0, min(start, len(audio_np)))
                    end = max(0, min(end, len(audio_np)))
                    
                    if end > start:
                        pieces.append(audio_np[start:end])
            
            if not pieces:
                logger.warning("⚠️ No se encontró audio del paciente. Devolviendo silencio.")
                processed_audio = np.zeros(int(sr * 1)) # 1 seg de silencio
            else:
                processed_audio = np.concatenate(pieces)
                
        else: 
            # MODO SILENCIO: Mantener duración, silenciar al médico
            mask = np.zeros_like(audio_np)
            for seg in segments:
                if seg.get("speaker") == target_speaker:
                    start = int(seg["start"] * sr)
                    end = int(seg["end"] * sr)
                    mask[start:end] = 1
            processed_audio = audio_np * mask

        # 4. GENERAR RESPUESTA
        buffer_out = io.BytesIO()
        sf.write(buffer_out, processed_audio, sr, format='WAV')
        buffer_out.seek(0)

        if return_json:
            # Respuesta JSON con metadatos + audio en base64
            audio_b64 = base64.b64encode(buffer_out.read()).decode('utf-8')
            return jsonify({
                "status": "success",
                "patient_id": target_speaker,
                "ai_model_used": OLLAMA_MODEL,
                "segments": segments,
                "audio_base64": audio_b64
            })
        else:
            # Respuesta directa de archivo WAV
            return send_file(
                buffer_out, 
                mimetype="audio/wav", 
                as_attachment=True, 
                download_name=f"patient_{target_speaker}.wav"
            )

    except Exception as e:
        logger.error(f"❌ Error crítico: {str(e)}")
        traceback.print_exc()
        return jsonify({"error": "Processing failed", "details": str(e)}), 500
    finally:
        # Limpieza de archivo temporal
        if input_path and os.path.exists(input_path):
            os.remove(input_path)

if __name__ == '__main__':
    # Ejecución local para depuración
    app.run(host="0.0.0.0", port=2021)