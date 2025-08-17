import sounddevice as sd
import scipy.io.wavfile as wav
from transformers import pipeline
import time

# Settings
SAMPLING_RATE = 16000
DURATION = 5  # seconds

# Load ASR pipeline (you can swap in another model here) (I'm thinking of using openai/whisper-small.en)
asr = pipeline("automatic-speech-recognition", model="openai/whisper-small")


def record_audio(duration):
    print(f"\n🎙️ Recording for {duration} seconds... (Speak now)")
    audio = sd.rec(
        int(SAMPLING_RATE * duration),
        samplerate=SAMPLING_RATE,
        channels=1,
        dtype="int16",
    )
    sd.wait()
    return audio


while True:
    user_input = (
        input("\nPress [Enter] to record, or type 'q' to quit: ").strip().lower()
    )
    if user_input == "q":
        print("👋 Exiting...")
        break

    # Record and save temporary file
    audio = record_audio(DURATION)
    wav.write("temp.wav", SAMPLING_RATE, audio)

    # Transcribe
    print("📝 Transcribing...")
    result = asr("temp.wav")
    print("📢 You said:", result["text"])

    time.sleep(1)
