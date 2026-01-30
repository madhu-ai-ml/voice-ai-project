from transformers import pipeline
# Vosk for STT, pyttsx3 for TTS, sounddevice for microphone input
# [Your voice] --> (Vosk) --> [Text] --> (tiny-gpt2 via pipeline) --> [Generated Text] --> (pyttsx3) --> [Spoken Audio]

import pyttsx3
import sounddevice as sd
import vosk
import queue
import json

# -------------------------------
generator = pipeline("text-generation", model="sshleifer/tiny-gpt2")
# Initialize TTS engine
engine = pyttsx3.init()

# Initialize Vosk STT
model_path = "/Users/madhu/vosk-model/vosk-model-small-en-us-0.15"  # <-- adjust path
model = vosk.Model(model_path)
q = queue.Queue()

def callback(indata, frames, time, status):
    q.put(bytes(indata))

# Dummy LLM: returns a canned response
# def dummy_llm(question: str) -> str:
#     return f"You asked: '{question}'. Here's a dummy response."
def local_llm(question: str) -> str:
    out = generator(question, max_new_tokens=50, do_sample=True)
    return out[0]["generated_text"]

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
# Get response from dummy LLM
# answer = dummy_llm(question)
answer = local_llm(question)
print("AI says:", answer)

# Speak the answer
engine.say(answer)
engine.runAndWait()