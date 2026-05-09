import os
import sys
import argparse


def _reexec_with_venv_python_if_available() -> None:
    """Re-exec the script with .venv Python when launched via system Python.

    This keeps `python local_run.py ...` working on Windows even when the
    global interpreter is missing project dependencies.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if os.name == "nt":
        venv_python = os.path.join(script_dir, ".venv", "Scripts", "python.exe")
    else:
        venv_python = os.path.join(script_dir, ".venv", "bin", "python")

    current = os.path.abspath(sys.executable)
    if os.path.exists(venv_python) and os.path.abspath(venv_python) != current:
        os.execv(venv_python, [venv_python, __file__, *sys.argv[1:]])


_reexec_with_venv_python_if_available()

import dvd.config as config
from dvd.dvd_core import DVDCoreAgent
from dvd.video_utils import load_video, decode_video_to_frames, download_srt_subtitle
from dvd.frame_caption import process_video, process_video_lite
from dvd.utils import extract_answer, is_placeholder_answer
from src.agent.memory_augmented_agent import MemoryAugmentedDVD

def main():
    parser = argparse.ArgumentParser(description="Run DVDCoreAgent on a video.")
    parser.add_argument("video_url", help="The URL of the video to process.")
    parser.add_argument("question", nargs="+", help="The question to ask about the video.")
    args = parser.parse_args()

    video_url = args.video_url
    question = " ".join(args.question)

    # Extract video ID from URL
    if "v=" in video_url:
        video_id = video_url.split("v=")[1]
    else:
        # Handle other URL formats if necessary
        video_id = os.path.splitext(os.path.basename(video_url))[0]


    video_path = os.path.join(config.VIDEO_DATABASE_FOLDER, "raw", f"{video_id}.mp4")
    frames_dir = os.path.join(config.VIDEO_DATABASE_FOLDER, video_id, "frames")
    captions_dir = os.path.join(config.VIDEO_DATABASE_FOLDER, video_id, "captions")
    video_db_path = os.path.join(config.VIDEO_DATABASE_FOLDER, video_id, "database.json")
    srt_path = os.path.join(config.VIDEO_DATABASE_FOLDER, video_id, "subtitles.srt")

    use_lite_mode = config.LITE_MODE
    subtitle_ready = os.path.exists(srt_path) and os.path.getsize(srt_path) > 0

    if use_lite_mode:
        print("Running in LITE_MODE.")
        if not subtitle_ready:
            if os.path.exists(srt_path) and os.path.getsize(srt_path) == 0:
                try:
                    os.remove(srt_path)
                except OSError:
                    pass
            print(f"Downloading SRT subtitle for {video_url} to {srt_path}...")
            try:
                download_srt_subtitle(video_url, srt_path)
                print("SRT subtitle downloaded.")
            except Exception as e:
                print(f"Error downloading subtitle: {e}")
                print("Falling back to full video processing for this run.")
                use_lite_mode = False
                config.LITE_MODE = False

        if use_lite_mode:
            print(f"SRT subtitle already exists at {srt_path}." if subtitle_ready else f"Using downloaded subtitles at {srt_path}.")
            process_video_lite(captions_dir, srt_path)
            caption_file = os.path.join(captions_dir, "captions.json")
        else:
            if not os.path.exists(video_path):
                print(f"Downloading video from {video_url} to {video_path}...")
                load_video(video_url, video_path)
                print("Video downloaded.")
            else:
                print(f"Video already exists at {video_path}.")

            if not os.path.exists(frames_dir) or not os.listdir(frames_dir):
                print(f"Decoding video to frames in {frames_dir}...")
                decode_video_to_frames(video_path)
                print("Video decoded.")
            else:
                print(f"Frames already exist in {frames_dir}.")

            caption_file = os.path.join(captions_dir, "captions.json")
            if not os.path.exists(caption_file):
                print("Processing video to get captions...")
                process_video(frames_dir, captions_dir)
                print("Captions generated.")
            else:
                print(f"Captions already exist at {caption_file}.")
    else:
        # Download video
        if not os.path.exists(video_path):
            print(f"Downloading video from {video_url} to {video_path}...")
            load_video(video_url, video_path)
            print("Video downloaded.")
        else:
            print(f"Video already exists at {video_path}.")

        # Decode video to frames
        if not os.path.exists(frames_dir) or not os.listdir(frames_dir):
            print(f"Decoding video to frames in {frames_dir}...")
            decode_video_to_frames(video_path)
            print("Video decoded.")
        else:
            print(f"Frames already exist in {frames_dir}.")

        # Get captions
        caption_file = os.path.join(captions_dir, "captions.json")
        if not os.path.exists(caption_file):
            print("Processing video to get captions...")
            process_video(frames_dir, captions_dir)
            print("Captions generated.")
        else:
            print(f"Captions already exist at {caption_file}.")

    # Initialize agent (baseline or memory-augmented)
    print("Initializing agent...")
    if config.MEMORY_ENABLED:
        agent = MemoryAugmentedDVD(video_db_path, caption_file, config.MAX_ITERATIONS)
        print("MemoryAugmentedDVD initialized.")
        print(f"Running agent with question: '{question}'")
        result = agent.answer_query(question, video_id)
        answer_text = (result.get("answer") or "").strip()
        if is_placeholder_answer(answer_text):
            answer_text = ""
        if not answer_text and result.get("messages"):
            extracted = extract_answer(result["messages"][-1]) or ""
            if not is_placeholder_answer(extracted):
                answer_text = extracted
        if not answer_text:
            answer_text = f"No textual answer returned (source={result.get('source', 'unknown')})."
        print(answer_text)
    else:
        agent = DVDCoreAgent(video_db_path, caption_file, config.MAX_ITERATIONS)
        print("DVDCoreAgent initialized.")
        print(f"Running agent with question: '{question}'")
        msgs = agent.run(question)
        print(extract_answer(msgs[-1]))

if __name__ == "__main__":
    main()

