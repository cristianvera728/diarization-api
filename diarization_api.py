import os
import io
import logging
import tempfile
import base64
import requests
import numpy as np
import soundfile as sf
import librosa
from flask import Flask, request, jsonify, send_file
import traceback

# --- CONFIGURACIÓN ---
app = Flask(__name__)

# Configuración de Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("DiarizationAPI")

# URL del Motor Whisper (Viene del docker-compose)
WHISPER_URL = os.environ.get("WHISPER_URL", "http://whisper-gpu-core:8000")

# --- FUNCIONES AUXILIARES ---

def detect_patient_speaker(segments, manual_speaker=None):
    """
    Decide qué hablante es el paciente.
    Por defecto devuelve 'SPEAKER_01' si no se especifica otra cosa.
    """
    if manual_speaker:
        return manual_speaker
    # Aquí podrías implementar lógica con LLM en el futuro
    return "SPEAKER_01"

# --- ENDPOINTS ---

@app.route('/health', methods=['GET'])
def health():
    """Endpoint para verificar que este contenedor está vivo"""
    return jsonify({"status": "api_online", "whisper_engine_url": WHISPER_URL}), 200

@app.route('/extract_patient', methods=['POST'])
def extract_patient():
    """
    1. Recibe audio.
    2. Envía a Whisper Engine para obtener tiempos y hablantes.
    3. Procesa el audio localmente (Corta o Silencia).
    4. Devuelve el audio procesado.
    """
    input_path = None
    
    # 1. VALIDACIÓN
    if 'audio' not in request.files:
        return jsonify({"error": "No se encontró el archivo 'audio' en la petición"}), 400

    file = request.files['audio']
    
    # Parámetros opcionales
    # 'cut' = recorta y une trozos. 'silence' = mantiene duración, mutea al resto.
    processing_mode = request.form.get('processing_mode', 'cut') 
    # 'true' para recibir JSON con base64, 'false' para recibir fichero WAV
    return_json = request.form.get('return_json', 'false').lower() == 'true'
    # Forzar identificación de hablante
    manual_speaker = request.form.get('patient_speaker', None)
    # Número de hablantes (opcional, se pasa al motor)
    num_speakers = request.form.get('num_speakers', None)

    logger.info(f"🔄 Procesando nuevo audio. Modo: {processing_mode}")

    try:
        # 2. GUARDAR TEMPORALMENTE (Entrada)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_in:
            input_path = temp_in.name
            file.save(input_path)

        # 3. LLAMAR AL MOTOR WHISPER (Servicio Externo)
        logger.info(f"📡 Enviando audio al motor en: {WHISPER_URL}/transcribe")
        
        with open(input_path, 'rb') as f_upload:
            files_payload = {'file': f_upload}
            data_payload = {}
            if num_speakers:
                data_payload['num_speakers'] = num_speakers
            
            # Petición al otro contenedor
            try:
                response = requests.post(
                    f"{WHISPER_URL}/transcribe", 
                    files=files_payload, 
                    data=data_payload,
                    timeout=300 # Esperar hasta 5 min al motor
                )
            except requests.exceptions.ConnectionError:
                return jsonify({
                    "error": "No se pudo conectar con Whisper Engine", 
                    "details": f"Verifica que el contenedor 'whisper-gpu-core' esté corriendo en la red 'ai-network'."
                }), 503

        if response.status_code != 200:
            return jsonify({"error": "Fallo en Whisper Engine", "details": response.text}), 500

        # Datos recibidos del motor
        whisper_data = response.json()
        segments = whisper_data.get("segments", [])
        language = whisper_data.get("language", "unknown")
        
        logger.info(f"✅ Transcripción recibida. Idioma: {language}. Segmentos: {len(segments)}")

        # 4. PROCESAMIENTO DE AUDIO (Lógica de negocio)
        target_speaker = detect_patient_speaker(segments, manual_speaker)
        logger.info(f"🎯 Filtrando audio para: {target_speaker}")

        # Cargar audio en memoria con Librosa (sr=None mantiene la calidad original)
        audio_np, sr = librosa.load(input_path, sr=None)
        
        processed_audio = None

        if processing_mode == 'cut':
            # --- MODO RECORTE ---
            pieces = []
            speaker_found = False
            for seg in segments:
                if seg.get("speaker") == target_speaker:
                    speaker_found = True
                    start_sample = int(seg["start"] * sr)
                    end_sample = int(seg["end"] * sr)
                    
                    # Proteger límites del array
                    start_sample = max(0, min(start_sample, len(audio_np)))
                    end_sample = max(0, min(end_sample, len(audio_np)))
                    
                    if end_sample > start_sample:
                        pieces.append(audio_np[start_sample:end_sample])
            
            if not speaker_found or not pieces:
                logger.warning("⚠️ No se encontró al hablante objetivo. Devolviendo silencio.")
                processed_audio = np.zeros(int(sr * 1)) # 1 seg silencio
            else:
                processed_audio = np.concatenate(pieces)
                
        else:
            # --- MODO SILENCIO (Mute others) ---
            mask = np.zeros_like(audio_np)
            speaker_found = False
            for seg in segments:
                if seg.get("speaker") == target_speaker:
                    speaker_found = True
                    start_sample = int(seg["start"] * sr)
                    end_sample = int(seg["end"] * sr)
                    mask[start_sample:end_sample] = 1
            
            processed_audio = audio_np * mask

        # 5. PREPARAR RESPUESTA
        # Escribir el resultado en un buffer de memoria
        buffer_out = io.BytesIO()
        sf.write(buffer_out, processed_audio, sr, format='WAV')
        buffer_out.seek(0)

        if return_json:
            # Respuesta rica: JSON + Audio Base64
            audio_b64 = base64.b64encode(buffer_out.read()).decode('utf-8')
            return jsonify({
                "status": "success",
                "patient_id": target_speaker,
                "mode": processing_mode,
                "segments": segments,
                "audio_base64": audio_b64
            })
        else:
            # Respuesta simple: Archivo WAV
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
        # Limpieza siempre
        if input_path and os.path.exists(input_path):
            os.remove(input_path)
            logger.info("🧹 Archivo temporal eliminado")

if __name__ == '__main__':
    # Esto es solo para dev local sin docker
    app.run(host="0.0.0.0", port=2021, debug=True)