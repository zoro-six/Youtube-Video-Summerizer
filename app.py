from flask import Flask, request, jsonify
from flask_cors import CORS
from youtube_transcript_api import YouTubeTranscriptApi
from transformers import pipeline
from urllib.parse import urlparse, parse_qs
import re

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Helper: clean YouTube URL
def clean_youtube_url(url):
    if "youtu.be" in url:
        video_id = url.split('/')[-1].split('?')[0]
        return f"https://www.youtube.com/watch?v={video_id}"
    elif "watch?v=" in url:
        parsed = urlparse(url)
        video_id = parse_qs(parsed.query).get('v', [None])[0]
        return f"https://www.youtube.com/watch?v={video_id}" if video_id else url
    return url

# Helper: extract video ID
def extract_video_id(url):
    regex = r"(?:v=|\/)([0-9A-Za-z_-]{11}).*"
    match = re.search(regex, url)
    return match.group(1) if match else None

# Helper: get transcript
def get_video_transcript(video_url, max_chars=4000):
    video_id = extract_video_id(video_url)
    transcript_list = YouTubeTranscriptApi.get_transcript(video_id)
    full_transcript = " ".join([item['text'] for item in transcript_list])
    return full_transcript[:max_chars]

# Helper: summarizer pipelines
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

def summarize_intro(text):
    summary = summarizer(text, max_length=130, min_length=50, do_sample=False)
    return summary[0]['summary_text']

def summarize_key_points(text):
    chunks = [text[i:i+1000] for i in range(0, len(text), 1000)]
    bullet_points = []
    for chunk in chunks[:3]:  # Limit to 3 chunks
        summary_chunk = summarizer(chunk, max_length=70, min_length=25, do_sample=False)
        bullet_points.append("• " + summary_chunk[0]['summary_text'].strip())
    return bullet_points

# API endpoint
@app.route('/summarize', methods=['POST'])
def summarize_video():
    try:
        data = request.get_json()
        youtube_url = data.get("url", "").strip()

        if not youtube_url:
            return jsonify({"error": "YouTube URL is required."}), 400

        cleaned_url = clean_youtube_url(youtube_url)
        transcript = get_video_transcript(cleaned_url)

        intro = summarize_intro(transcript[:1000])
        key_points = summarize_key_points(transcript[1000:])

        return jsonify({
            "introduction": intro,
            "key_points": key_points
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Run app
if __name__ == "__main__":
    # app.run(debug=True)
    app.run(host='0.0.0.0', port=5000, debug=True)
