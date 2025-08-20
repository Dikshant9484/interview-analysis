import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode
import cv2
import av
import numpy as np
import os
import nltk
from deepface import DeepFace
from nltk.sentiment import SentimentIntensityAnalyzer
from transformers import pipeline
import whisper

# ------------------ NLP Setup ------------------
nltk.download("vader_lexicon")
sia = SentimentIntensityAnalyzer()
whisper_model = whisper.load_model("base")
grammar_model = pipeline("text2text-generation", model="vennify/t5-base-grammar-correction")

filler_words = ['um', 'uh', 'like', 'so', 'you know', 'actually']

# ------------------ Emotion Processor ------------------
class EmotionVideoProcessor:
    def __init__(self):
        self.last_emotion = "N/A"

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        try:
            result = DeepFace.analyze(img, actions=['emotion'], enforce_detection=False)
            emotion = result[0]['dominant_emotion']
        except:
            emotion = "No face"
        self.last_emotion = emotion
        cv2.putText(img, f'Emotion: {emotion}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        return av.VideoFrame.from_ndarray(img, format="bgr24")

# ------------------ Audio Processor ------------------
class AudioProcessor:
    def __init__(self):
        self.buffer = bytes()

    def recv(self, frame: av.AudioFrame):
        audio = frame.to_ndarray().flatten().astype(np.float32).tobytes()
        self.buffer += audio
        return frame

# ------------------ NLP Analysis ------------------
def analyze_text(transcript):
    st.subheader("📝 Transcript")
    st.write(transcript)

    st.subheader("📊 Sentiment")
    sentiment = sia.polarity_scores(transcript)
    st.json(sentiment)

    st.subheader("🗣️ Filler Words Count")
    words = transcript.lower().split()
    fillers = {w: words.count(w) for w in filler_words if w in words}
    st.write(fillers)

    st.subheader("🛠️ Grammar Suggestions")
    try:
        corrected = grammar_model(f"grammar: {transcript}")
        st.write(corrected[0]["generated_text"])
    except:
        st.warning("Grammar model failed or timed out.")

# ------------------ Streamlit Main App ------------------
def main():
    st.set_page_config(page_title="AI Interview Analyzer", layout="wide")
    st.title("🧠 AI Interview Analysis")

    tab1, tab2 = st.tabs(["🎥 Video (Emotion)", "🎙️ Audio (Speech)"])

    with tab1:
        ctx_video = webrtc_streamer(
            key="video",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=EmotionVideoProcessor,
            media_stream_constraints={"video": True, "audio": False},
        )
        if ctx_video.video_processor:
            st.markdown(f"### 😐 Emotion: **{ctx_video.video_processor.last_emotion}**")

    with tab2:
        ctx_audio = webrtc_streamer(
            key="audio",
            mode=WebRtcMode.SENDONLY,
            audio_processor_factory=AudioProcessor,
            media_stream_constraints={"video": False, "audio": True},
        )

        if st.button("🎧 Analyze Audio"):
            if ctx_audio.audio_processor:
                with open("temp.wav", "wb") as f:
                    f.write(ctx_audio.audio_processor.buffer)

                with st.spinner("Transcribing..."):
                    result = whisper_model.transcribe("temp.wav")
                    analyze_text(result["text"])

                os.remove("temp.wav")

if __name__ == "__main__":
    main()
