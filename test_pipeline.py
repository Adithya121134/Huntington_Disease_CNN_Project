import os
import urllib.request
import uuid

from agents.facial_agent import FacialAgent
from agents.fusion_agent import FusionAgent
from agents.gait_agent import GaitAgent
from agents.genetic_agent import GeneticAgent
from agents.preprocessor import Preprocessor
from agents.speech_agent import SpeechAgent
from agents.xai_agent import XAIAgent
from app import generate_pdf


def test_pipeline():
    os.makedirs("uploads", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    # 1. Download a sample video (using a public small sample video URL)
    video_url = "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/person-bicycle-car-detection.mp4"
    video_path = os.path.join("uploads", "sample_test.mp4")

    print("[TEST LOG] Downloading sample video...")
    try:
        urllib.request.urlretrieve(video_url, video_path)
        print(f"[TEST LOG] Video saved to: {video_path}")
    except Exception as e:
        print(f"[TEST ERROR] Failed to download video: {e}")
        return

    # 2. Run Preprocessor
    print("\n[TEST LOG] Running Preprocessor...")
    preprocessor = Preprocessor()
    try:
        prep_data = preprocessor.preprocess(video_path)
        face_frames = prep_data["face_frames"]
        pose_frames = prep_data["pose_frames"]
        audio_path = prep_data["audio_path"]
        print(f"[TEST LOG] Preprocessor complete. Face frames: {len(face_frames)}, Pose frames: {len(pose_frames)}")
    except Exception as e:
        print(f"[TEST ERROR] Preprocessor failed: {e}")
        return

    has_face = prep_data.get("has_face", True)
    has_gait = prep_data.get("has_gait", True)
    has_speech = prep_data.get("has_speech", True)

    # 3. Run Facial Agent
    print("\n[TEST LOG] Running Facial Agent...")
    facial_agent = FacialAgent()
    try:
        facial_score = facial_agent.analyse(face_frames, video_path=video_path, has_face=has_face)
        print(f"[TEST LOG] Facial Agent Output: {facial_score}")
    except Exception as e:
        print(f"[TEST ERROR] Facial Agent failed: {e}")
        return

    # 4. Run Gait Agent
    print("\n[TEST LOG] Running Gait Agent...")
    gait_agent = GaitAgent()
    try:
        gait_score = gait_agent.analyse(pose_frames, has_gait=has_gait)
        print(f"[TEST LOG] Gait Agent Output: {gait_score}")
    except Exception as e:
        print(f"[TEST ERROR] Gait Agent failed: {e}")
        return

    # 5. Run Speech Agent
    print("\n[TEST LOG] Running Speech Agent...")
    speech_agent = SpeechAgent()
    try:
        speech_score = speech_agent.analyse(audio_path, has_speech=has_speech)
        print(f"[TEST LOG] Speech Agent Output: {speech_score}")
    except Exception as e:
        print(f"[TEST ERROR] Speech Agent failed: {e}")
        return

    # 6. Run Genetic Agent
    cag_value = 42
    print(f"\n[TEST LOG] Running Genetic Agent (CAG = {cag_value})...")
    genetic_agent = GeneticAgent()
    try:
        genetic_score = genetic_agent.analyse(cag_value)
        print(f"[TEST LOG] Genetic Agent Output: {genetic_score}")
    except Exception as e:
        print(f"[TEST ERROR] Genetic Agent failed: {e}")
        return

    # 7. Run Fusion Agent
    print("\n[TEST LOG] Running Fusion Agent...")
    fusion_agent = FusionAgent()
    try:
        fused_results = fusion_agent.fuse(facial_score, gait_score, speech_score, genetic_score)
        print(f"[TEST LOG] Fusion Agent Output: {fused_results}")
    except Exception as e:
        print(f"[TEST ERROR] Fusion Agent failed: {e}")
        return

    # 8. Run XAI Agent
    print("\n[TEST LOG] Running XAI Agent...")
    xai_agent = XAIAgent()
    try:
        explanation = xai_agent.explain(facial_score, gait_score, speech_score, genetic_score, fused_results)
        print(f"[TEST LOG] XAI Agent Output: {explanation}")
    except Exception as e:
        print(f"[TEST ERROR] XAI Agent failed: {e}")
        return

    # 9. Generate PDF Report
    results = {
        "facial_results": facial_score,
        "gait_results": gait_score,
        "speech_results": speech_score,
        "genetic_results": genetic_score,
        "fusion_results": fused_results,
        "explanation": explanation,
        "video_metadata": {
            "duration": prep_data.get("duration", 0.0),
            "fps": prep_data.get("fps", 0.0),
            "width": prep_data.get("width", 0),
            "height": prep_data.get("height", 0),
            "readable_frames": prep_data.get("readable_frames", 0),
            "corrupted_frames": prep_data.get("corrupted_frames", 0),
            "face_detections": prep_data.get("face_detections", 0),
            "pose_detections": prep_data.get("pose_detections", 0),
            "audio_exists": prep_data.get("audio_exists", False),
            "video_name": "sample_test.mp4"
        }
    }

    print("\n[TEST LOG] Generating PDF Report...")
    pdf_filename = f"report_{uuid.uuid4().hex}.pdf"
    pdf_path = os.path.join("outputs", pdf_filename)
    try:
        generate_pdf(results, pdf_path)
        if os.path.exists(pdf_path) and os.path.getsize(pdf_path) > 0:
            print(f"[TEST LOG] PDF successfully generated at: {pdf_path}")
        else:
            raise FileNotFoundError("Generated PDF is empty or missing.")
    except Exception as e:
        print(f"[TEST ERROR] PDF generation failed: {e}")
        return

    print("\n====================================")
    print("All agents passed")
    print("====================================")

if __name__ == "__main__":
    test_pipeline()
