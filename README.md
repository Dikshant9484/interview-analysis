🧠 AI Interview Analyzer

An AI-powered interview analysis tool built with Streamlit, DeepFace, Whisper, and NLP models.
It analyzes facial emotions, speech sentiment, filler words, and grammar in real time, helping candidates and recruiters get structured insights from interviews.

🚀 Features

🎥 Real-Time Emotion Detection (via webcam using DeepFace)

🎙 Speech-to-Text Transcription (OpenAI Whisper)

📊 Sentiment Analysis (NLTK Vader SentimentIntensityAnalyzer)

🗣 Filler Word Detection (um, uh, like, etc.)

🛠 Grammar Correction (T5-based grammar correction model)

📈 Interactive UI with Streamlit Tabs



🖥️ UI Workflow

Video Tab → Detects real-time emotions from the webcam feed.

Audio Tab → Records microphone input, saves as .wav, transcribes speech, and analyzes text for:

Sentiment Score

Filler Words Count

Grammar Suggestions

📊 Example Output

Emotion → Happy / Sad / Neutral / Angry

Sentiment → { "pos": 0.65, "neu": 0.30, "neg": 0.05 }

Filler Words → { "um": 3, "like": 2 }

Grammar Fix → "Corrected transcript with improved grammar."

🔮 Future Enhancements

Multi-speaker diarization (detect who is speaking)

Performance benchmarking (confidence, fluency, clarity scores)

Export results as PDF/CSV reports
