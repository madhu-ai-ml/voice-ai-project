import pyttsx3
import sounddevice as sd
import vosk
import queue
import json
import requests
import os


# How it behaves:

# You speak → Vosk transcribes → Hugging Face API generates response → pyttsx3 speaks it


# -------------------------------
# Initialize TTS engine
engine = pyttsx3.init()

# Initialize Vosk STT
model_path = "/Users/madhu/vosk-model/vosk-model-small-en-us-0.15"  # <-- adjust path
model = vosk.Model(model_path)
q = queue.Queue()

def callback(indata, frames, time, status):
    q.put(bytes(indata))

# -------------------------------
# Replace dummy LLM with API call
# HF_MODEL = "togethercomputer/RedPajama-INCITE-7B-Chat"  # hosted model
# HF_MODEL = "google/flan-t5-small"
# HF_MODEL = "bloomz-560m"
HF_MODEL = "microsoft/DialoGPT-small"
HF_API_URL = f"https://api-inference.huggingface.co/models/{HF_MODEL}"
HF_API_TOKEN = os.getenv("HF_API_TOKEN")  # Set this as an environment variable
headers = {"Authorization": f"Bearer {HF_API_TOKEN}"} if HF_API_TOKEN else {}

def query_llm_api(question: str) -> str:
    payload = {"inputs": question, "parameters": {"max_new_tokens": 128}}
    response = requests.post(HF_API_URL, headers=headers, json=payload)
    if response.status_code != 200:
        return f"Error: {response.status_code}, {response.text}"
    data = response.json()
    return data[0]["generated_text"] if isinstance(data, list) else str(data)

# -------------------------------
# Record voice and recognize
with sd.RawInputStream(samplerate=16000, blocksize=8000, dtype='int16',
                       channels=1, callback=callback):
    rec = vosk.KaldiRecognizer(model, 16000)
    print("Ask your question:")
    while True:
        data = q.get()
        if rec.AcceptWaveform(data):
            result = json.loads(rec.Result())
            question = result.get("text", "")
            if question:
                break

# -------------------------------
# Get response from hosted LLM API
answer = query_llm_api(question)
print("AI says:", answer)

# Speak the answer
engine.say(answer)
engine.runAndWait()