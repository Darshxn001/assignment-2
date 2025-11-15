"""
REAL-TIME Voice Ticket Creator with Pipecat AI Agent
Live conversation with AI agent, ElevenLabs TTS, Whisper STT
"""

from flask import Flask, request, jsonify, send_from_directory
from dotenv import load_dotenv
from werkzeug.utils import secure_filename
import os
import logging
from datetime import datetime
import requests
import uuid
import threading
import time
import json
import subprocess
import wave
import tempfile

# Setup logging FIRST before anything else
os.makedirs('logs', exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/app.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Load environment
load_dotenv()

# Create Flask app
app = Flask(__name__)

# Setup audio directory
AUDIO_DIR = os.path.abspath('audio_files')
os.makedirs(AUDIO_DIR, exist_ok=True)

# Environment variables
NGROK_URL = os.getenv('NGROK_URL', 'http://localhost:8000')
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
PLIVO_AUTH_ID = os.getenv('PLIVO_AUTH_ID')
PLIVO_AUTH_TOKEN = os.getenv('PLIVO_AUTH_TOKEN')
ELEVENLABS_API_KEY = os.getenv('ELEVENLABS_API_KEY')

logger.info(f"🔧 Configuration: NGROK_URL={NGROK_URL}")
logger.info(f"📁 Audio directory: {AUDIO_DIR}")

# Store calls and conversations
CALL_DATABASE = {}
CONVERSATION_HISTORY = {}

# Try to import Pipecat
try:
    from pipecat.services.openai.stt import OpenAISTTService
    from pipecat.services.openai.llm import OpenAILLMService
    from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
    PIPECAT_AVAILABLE = True
    logger.info("✅ Pipecat AI available")
except Exception as e:
    PIPECAT_AVAILABLE = False
    logger.warning(f"⚠️ Pipecat not available: {e}")


def get_elevenlabs_tts(text: str) -> str:
    """Generate speech from text using ElevenLabs and return hosted URL"""
    try:
        if not ELEVENLABS_API_KEY:
            logger.warning("⚠️ ElevenLabs API key not configured")
            return None
        
        logger.info(f"🎤 Generating speech: {text[:60]}...")
        
        # Rachel voice ID
        voice_id = "21m00Tcm4TlvDq8ikWAM"
        
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
        headers = {
            "xi-api-key": ELEVENLABS_API_KEY,
            "Content-Type": "application/json"
        }
        payload = {
            "text": text,
            "model_id": "eleven_turbo_v2",
            "voice_settings": {
                "stability": 0.5,
                "similarity_boost": 0.75
            }
        }
        
        response = requests.post(url, json=payload, headers=headers, timeout=15)
        
        if response.status_code == 200:
            logger.info(f"✅ Speech generated: {len(response.content)} bytes")
            
            # Save audio file locally (ElevenLabs returns MP3)
            filename = f"audio_{uuid.uuid4().hex[:8]}.mp3"
            filepath = os.path.join(AUDIO_DIR, filename)
            
            with open(filepath, 'wb') as f:
                f.write(response.content)
            
            # Return hosted URL (Plivo can play MP3 directly)
            audio_url = f"{NGROK_URL}/audio/{filename}"
            logger.info(f"📁 Audio saved: {audio_url}")
            return audio_url
        else:
            logger.error(f"❌ ElevenLabs error: {response.status_code} - {response.text}")
            return None
            
    except Exception as e:
        logger.error(f"❌ ElevenLabs TTS failed: {e}")
        return None


def transcribe_with_whisper(audio_data: bytes) -> str:
    """Transcribe audio using OpenAI Whisper"""
    
    if not OPENAI_API_KEY:
        logger.warning("⚠️ OpenAI API key not configured")
        return None
    
    try:
        logger.info("🎙️ Transcribing with Whisper...")
        
        with tempfile.NamedTemporaryFile(suffix='.mp3', delete=False) as tmp:
            tmp.write(audio_data)
            tmp_path = tmp.name
        
        try:
            from openai import OpenAI
            client = OpenAI(api_key=OPENAI_API_KEY)
            
            with open(tmp_path, 'rb') as audio_file:
                transcript = client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file
                )
                
                transcription = transcript.text.strip()
                
                if transcription:
                    logger.info(f"📝 [WHISPER] Transcribed: {transcription}")
                    return transcription
                else:
                    logger.warning("⚠️ Empty transcription received")
                    return None
                    
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
                
    except Exception as e:
        logger.error(f"❌ Transcription failed: {e}")
        return None


def get_llm_response(user_input: str, call_uuid: str) -> str:
    """Get AI response using OpenAI LLM"""
    
    if not OPENAI_API_KEY:
        logger.warning("⚠️ OpenAI API key not configured")
        return "I'm sorry, I'm having trouble understanding. Can you please describe your issue?"
    
    try:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)
        
        # Build conversation history
        if call_uuid not in CONVERSATION_HISTORY:
            CONVERSATION_HISTORY[call_uuid] = []
        
        CONVERSATION_HISTORY[call_uuid].append({
            "role": "user",
            "content": user_input
        })
        
        # Get response from GPT
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[
                {
                    "role": "system",
                    "content": """You are a helpful customer support AI agent. Your job is to:
1. Listen to customer issues
2. Ask clarifying questions if needed
3. Be empathetic and professional
4. Keep responses concise (2-3 sentences max)
5. End the conversation politely after you understand the issue"""
                }
            ] + CONVERSATION_HISTORY[call_uuid],
            max_tokens=150,
            temperature=0.7
        )
        
        ai_response = response.choices[0].message.content
        logger.info(f"🤖 [AI AGENT] Response: {ai_response}")
        
        # Store in history
        CONVERSATION_HISTORY[call_uuid].append({
            "role": "assistant",
            "content": ai_response
        })
        
        return ai_response
        
    except Exception as e:
        logger.error(f"❌ LLM error: {e}")
        return "I apologize, I'm experiencing technical difficulties. Please try again."


def classify_issue(text: str) -> str:
    """Classify support issue"""
    text_lower = text.lower()
    
    if any(w in text_lower for w in ['bill', 'charge', 'payment', 'invoice', 'refund']):
        return 'Billing'
    elif any(w in text_lower for w in ['message', 'sms', 'text', 'deliver', 'fail']):
        return 'Messaging'
    elif any(w in text_lower for w in ['call', 'phone', 'voice', 'audio']):
        return 'Voice'
    elif 'sms' in text_lower:
        return 'SMS'
    else:
        return 'General'


def create_zendesk_ticket(subject, description, category):
    """Create Zendesk ticket"""
    
    subdomain = os.getenv('ZENDESK_SUBDOMAIN')
    email = os.getenv('ZENDESK_EMAIL')
    api_token = os.getenv('ZENDESK_API_TOKEN')
    
    if not all([subdomain, email, api_token]):
        logger.warning("⚠️ Zendesk not configured, using mock")
        return f"MOCK-{uuid.uuid4().hex[:6].upper()}"
    
    try:
        url = f"https://{subdomain}.zendesk.com/api/v2/tickets"
        payload = {
            "ticket": {
                "subject": subject,
                "description": f"[{category}] {description}",
                "priority": "normal",
                "status": "new"
            }
        }
        response = requests.post(
            url,
            json=payload,
            auth=(f'{email}/token', api_token),
            timeout=10
        )
        
        if response.status_code == 201:
            ticket_id = response.json()['ticket']['id']
            logger.info(f"✅ Zendesk Ticket: #{ticket_id}")
            return ticket_id
        else:
            logger.warning(f"⚠️ Zendesk {response.status_code}")
            return f"MOCK-{uuid.uuid4().hex[:6].upper()}"
    
    except Exception as e:
        logger.error(f"❌ Zendesk: {e}")
        return f"ERROR-{uuid.uuid4().hex[:6].upper()}"
    """Classify support issue"""
    text_lower = text.lower()
    
    if any(w in text_lower for w in ['bill', 'charge', 'payment', 'invoice', 'refund']):
        return 'Billing'
    elif any(w in text_lower for w in ['message', 'sms', 'text', 'deliver', 'fail']):
        return 'Messaging'
    elif any(w in text_lower for w in ['call', 'phone', 'voice', 'audio']):
        return 'Voice'
    elif 'sms' in text_lower:
        return 'SMS'
    else:
        return 'General'


def get_recording_url_from_plivo(call_uuid: str) -> str:
    """Fetch recording URL from Plivo Recordings API"""
    try:
        logger.info(f"📡 Fetching recording URL from Plivo for call {call_uuid}")
        
        if not PLIVO_AUTH_ID or not PLIVO_AUTH_TOKEN:
            logger.error("❌ Plivo credentials not configured")
            return None
        
        url = f"https://api.plivo.com/v1/Account/{PLIVO_AUTH_ID}/Recording/"
        params = {'call_uuid': call_uuid}
        
        response = requests.get(
            url,
            params=params,
            auth=(PLIVO_AUTH_ID, PLIVO_AUTH_TOKEN),
            timeout=10
        )
        
        logger.info(f"Plivo API Response Status: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            recordings = data.get('objects', [])
            
            if recordings and len(recordings) > 0:
                recording_url = recordings[0].get('recording_url')
                if recording_url:
                    logger.info(f"✅ Recording URL fetched: {recording_url}")
                    return recording_url
                else:
                    logger.warning("⚠️ Recording found but no URL")
                    return None
            else:
                logger.warning(f"⚠️ No recordings found for call {call_uuid}")
                return None
        else:
            logger.error(f"❌ Plivo API error: {response.status_code} - {response.text}")
            return None
            
    except Exception as e:
        logger.error(f"❌ Failed to fetch recording URL: {e}")
        return None


def download_recording(recording_url: str) -> bytes:
    """Download recording from Plivo"""
    try:
        logger.info(f"⬇️ Downloading recording: {recording_url}")
        response = requests.get(recording_url, timeout=30)
        response.raise_for_status()
        logger.info(f"✅ Recording downloaded: {len(response.content)} bytes")
        return response.content
    except Exception as e:
        logger.error(f"❌ Failed to download recording: {e}")
        return None


def process_customer_input(call_uuid: str, recording_url: str):
    """Download, transcribe, get AI response, and play it back"""
    
    try:
        logger.info(f"🔄 Processing customer input for {call_uuid}")
        
        # If recording_url is empty, fetch from Plivo API
        if not recording_url or recording_url.strip() == '':
            logger.info("📡 Recording URL empty, fetching from Plivo API...")
            
            for attempt in range(5):
                time.sleep(2 if attempt == 0 else 1)
                recording_url = get_recording_url_from_plivo(call_uuid)
                if recording_url:
                    logger.info(f"✅ Recording URL obtained on attempt {attempt + 1}")
                    break
                logger.warning(f"⏳ Attempt {attempt + 1}/5: Recording not ready yet...")
            
            if not recording_url:
                logger.error(f"❌ Could not get recording URL after retries")
                # Set default response
                CALL_DATABASE[call_uuid]['last_response'] = f'''<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Speak>Thank you for calling. We couldn't process your request. Goodbye.</Speak>
    <Hangup/>
</Response>
'''
                return
        
        # Download recording
        audio_data = download_recording(recording_url)
        if not audio_data:
            logger.error("Failed to download recording")
            CALL_DATABASE[call_uuid]['last_response'] = f'''<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Speak>Thank you for calling. Goodbye.</Speak>
    <Hangup/>
</Response>
'''
            return
        
        # Transcribe with Whisper
        transcription = transcribe_with_whisper(audio_data)
        if not transcription:
            logger.error("Failed to transcribe - empty audio or error")
            # Set default response with error handling
            CALL_DATABASE[call_uuid]['last_response'] = f'''<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Speak>I didn't hear your message clearly. Thank you for calling.</Speak>
    <Hangup/>
</Response>
'''
            return
        
        logger.info(f"✅ Customer said: {transcription}")
        
        # Get AI response
        ai_response = get_llm_response(transcription, call_uuid)
        if not ai_response:
            ai_response = "I'm sorry, I'm having trouble processing that. Could you please repeat?"
        
        logger.info(f"🤖 AI response: {ai_response}")
        
        # Generate speech for response
        audio_url = get_elevenlabs_tts(ai_response)
        
        if audio_url:
            # Try to play audio file first
            xml = f'''<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Play>{audio_url}</Play>
    <Wait length="1"/>
    <Record maxLength="120" 
            timeout="3"
            finishOnKey="#" 
            playBeep="true"
            action="{NGROK_URL}/plivo/transcribe" 
            method="POST" />
</Response>
'''
            logger.info(f"🎤 AI response audio: {audio_url}")
        else:
            # Fallback to Speak
            xml = f'''<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Speak>{ai_response}</Speak>
    <Record maxLength="120" 
            timeout="3"
            finishOnKey="#" 
            playBeep="true"
            action="{NGROK_URL}/plivo/transcribe" 
            method="POST" />
</Response>
'''
            logger.warning("⚠️ Using Speak fallback for response")
        
        # Store the response
        if call_uuid in CALL_DATABASE:
            CALL_DATABASE[call_uuid]['last_response'] = xml
        
    except Exception as e:
        logger.error(f"❌ Error processing input: {e}")
        # Set error response
        CALL_DATABASE[call_uuid]['last_response'] = f'''<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Speak>Sorry, we encountered an error. Thank you for calling.</Speak>
    <Hangup/>
</Response>
'''


def finalize_call(call_uuid: str):
    """Log conversation after call ends and create Zendesk ticket"""
    
    try:
        if call_uuid not in CALL_DATABASE:
            return
        
        # Get conversation transcript
        conversation = CONVERSATION_HISTORY.get(call_uuid, [])
        transcript = "\n".join([f"{msg['role'].upper()}: {msg['content']}" for msg in conversation])
        
        # Classify based on conversation
        category = classify_issue(transcript)
        logger.info(f"🏷️ [CLASSIFICATION] Category: {category}")
        logger.info(f"📋 [CONVERSATION LOG]\n{transcript}")
        
        # Create Zendesk ticket
        ticket_id = create_zendesk_ticket(
            subject=f"Support Request - {category}",
            description=transcript,
            category=category
        )
        
        # Update call record
        CALL_DATABASE[call_uuid].update({
            'transcription': transcript,
            'category': category,
            'ticket_id': ticket_id,
            'status': 'completed'
        })
        
        logger.info(f"✅ [CALL COMPLETED] Ticket #{ticket_id} created for {category}")
        
    except Exception as e:
        logger.error(f"❌ Error finalizing call: {e}")
        CALL_DATABASE[call_uuid]['status'] = 'error'


# ========== PLIVO WEBHOOKS ==========

@app.route('/plivo/answer', methods=['GET', 'POST'])
def plivo_answer():
    """Answer incoming call and start AI conversation"""
    
    from_number = request.args.get('From') or request.values.get('From', 'Unknown')
    call_uuid = request.args.get('CallUUID') or request.values.get('CallUUID', str(uuid.uuid4()))
    
    logger.info(f"📞 NEW CALL - UUID: {call_uuid} | From: {from_number}")
    
    # Store call
    CALL_DATABASE[call_uuid] = {
        'from': from_number,
        'started_at': datetime.now().isoformat(),
        'transcription': '',
        'category': '',
        'status': 'active',
        'call_uuid': call_uuid
    }
    
    # Initialize conversation history
    CONVERSATION_HISTORY[call_uuid] = []
    
    # Get initial greeting
    initial_greeting = "Hello! Thank you for calling our support line. How can I help you today?"
    logger.info(f"🎤 Initial greeting: {initial_greeting}")
    
    # Generate speech for greeting
    audio_url = get_elevenlabs_tts(initial_greeting)
    
    if audio_url:
        xml = f'''<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Wait length="1"/>
    <Play>{audio_url}</Play>
    <Wait length="1"/>
    <Record maxLength="120" 
            timeout="3"
            finishOnKey="#" 
            playBeep="true"
            action="{NGROK_URL}/plivo/transcribe" 
            method="POST" />
</Response>
'''
        logger.info(f"✅ Greeting audio URL: {audio_url}")
    else:
        xml = f'''<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Speak>{initial_greeting}</Speak>
    <Record maxLength="120" 
            timeout="3"
            finishOnKey="#" 
            playBeep="true"
            action="{NGROK_URL}/plivo/transcribe" 
            method="POST" />
</Response>
'''
        logger.info("⚠️ Using Speak fallback")
    
    logger.info("✅ Greeting sent, listening for customer input")
    return xml, 200, {'Content-Type': 'application/xml'}


@app.route('/plivo/transcribe', methods=['GET', 'POST'])
def plivo_transcribe():
    """Handle customer recording - Transcribe with Whisper and get AI response"""
    
    call_uuid = request.args.get('CallUUID') or request.values.get('CallUUID', 'unknown')
    recording_url = request.args.get('RecordingURL') or request.values.get('RecordingURL', '')
    
    logger.info(f"🎙️ Customer recording received for call: {call_uuid}")
    
    # Process synchronously (not in background)
    process_customer_input(call_uuid, recording_url)
    
    # Get the stored response XML
    response_xml = None
    if call_uuid in CALL_DATABASE and 'last_response' in CALL_DATABASE[call_uuid]:
        response_xml = CALL_DATABASE[call_uuid]['last_response']
    
    # Default fallback response
    if not response_xml:
        response_xml = f'''<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Speak>Thank you for calling. Goodbye.</Speak>
    <Hangup/>
</Response>
'''
    
    logger.info(f"📤 Sending response XML to Plivo")
    return response_xml, 200, {'Content-Type': 'application/xml'}


@app.route('/plivo/hangup', methods=['GET', 'POST'])
def plivo_hangup():
    """Call ended - Finalize"""
    
    call_uuid = request.args.get('CallUUID') or request.values.get('CallUUID', 'unknown')
    call_duration = request.args.get('CallDuration') or request.values.get('CallDuration', 0)
    
    if call_uuid in CALL_DATABASE:
        CALL_DATABASE[call_uuid]['status'] = 'ended'
        CALL_DATABASE[call_uuid]['duration'] = int(call_duration)
    
    logger.info(f"📴 CALL ENDED - UUID: {call_uuid}")
    
    # Finalize
    finalize_call(call_uuid)
    
    logger.info(f"Summary: {CALL_DATABASE.get(call_uuid, {})}")
    
    return jsonify({'status': 'ok'})


# ========== AUDIO SERVING ==========

@app.route('/audio/<filename>', methods=['GET'])
def serve_audio(filename):
    """Serve audio files"""
    try:
        return send_from_directory(AUDIO_DIR, secure_filename(filename), mimetype='audio/mpeg')
    except Exception as e:
        logger.error(f"❌ Error serving audio: {e}")
        return jsonify({'error': 'Audio file not found'}), 404


# ========== MONITORING ==========

@app.route('/test-audio', methods=['GET'])
def test_audio():
    """Test audio playback"""
    test_text = "Testing audio playback. If you can hear this, the system is working correctly."
    audio_url = get_elevenlabs_tts(test_text)
    
    if audio_url:
        xml = f'''<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Speak>Starting audio test</Speak>
    <Wait length="1"/>
    <Play>{audio_url}</Play>
    <Speak>Test complete</Speak>
</Response>
'''
        logger.info(f"🔧 Test audio URL: {audio_url}")
        return xml, 200, {'Content-Type': 'application/xml'}
    else:
        return jsonify({'error': 'Failed to generate audio'}), 500


@app.route('/health', methods=['GET'])
def health():
    """Health check"""
    return jsonify({
        'status': 'healthy',
        'total_calls': len(CALL_DATABASE),
        'active_calls': sum(1 for c in CALL_DATABASE.values() if c['status'] == 'active'),
        'completed_calls': sum(1 for c in CALL_DATABASE.values() if c['status'] == 'completed')
    })


@app.route('/calls', methods=['GET'])
def get_calls():
    """View all calls"""
    return jsonify(CALL_DATABASE)


@app.route('/calls/<call_uuid>', methods=['GET'])
def get_call(call_uuid):
    """View specific call"""
    if call_uuid in CALL_DATABASE:
        return jsonify(CALL_DATABASE[call_uuid])
    return jsonify({'error': 'Call not found'}), 404


@app.route('/conversation/<call_uuid>', methods=['GET'])
def get_conversation(call_uuid):
    """Get conversation history for a call"""
    if call_uuid in CONVERSATION_HISTORY:
        return jsonify({'conversation': CONVERSATION_HISTORY[call_uuid]})
    return jsonify({'error': 'No conversation found'}), 404


@app.route('/stats', methods=['GET'])
def get_stats():
    """Statistics"""
    categories = {}
    for call in CALL_DATABASE.values():
        cat = call.get('category', 'Unknown')
        if cat:
            categories[cat] = categories.get(cat, 0) + 1
    
    return jsonify({
        'total_calls': len(CALL_DATABASE),
        'completed_calls': sum(1 for c in CALL_DATABASE.values() if c['status'] == 'completed'),
        'categories': categories,
        'tickets_created': sum(1 for c in CALL_DATABASE.values() if c.get('ticket_id'))
    })


if __name__ == '__main__':
    logger.info("""
    🚀 Starting Voice Ticket Creator with AI Agent
    
    📡 Flow:
    1. Customer calls
    2. AI greets (ElevenLabs TTS)
    3. Customer speaks issue
    4. Whisper transcribes (STT)
    5. GPT-4 generates response (LLM)
    6. ElevenLabs speaks response (TTS)
    7. Loop continues until call ends
    8. Conversation logged and classified
    
    ✅ Features:
    - Real-time voice conversation
    - ElevenLabs TTS (Natural voices)
    - Whisper STT (Accurate transcription)
    - GPT-4 LLM (Intelligent responses)
    - Plivo Integration
    
    ⚙️ Requirements in .env:
    - OPENAI_API_KEY
    - ELEVENLABS_API_KEY
    - PLIVO_AUTH_ID
    - PLIVO_AUTH_TOKEN
    - NGROK_URL (your ngrok tunnel)
    """)
    
    app.run(host='0.0.0.0', port=8000, debug=True)