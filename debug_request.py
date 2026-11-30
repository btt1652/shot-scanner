"""Debug script to replicate the frame preparation and OpenRouter request process.

This script:
1. Samples a few frames from a video using the same logic as scs analyze
2. Saves the prepared frames as JPEG images for manual inspection
3. Sends the same frames to OpenRouter with the same config
4. Prints the raw response so you can compare with scs output

Usage:
    python debug_request.py /path/to/video.mp4
    python debug_request.py /path/to/video.mp4 --run-id 6
    python debug_request.py /path/to/video.mp4 --frame-index 100 200 300
"""
import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Add the project to path
sys.path.insert(0, str(Path(__file__).parent))
from scs.config import load_config, get_config_value, get_questions
from scs.cache import CacheDB, _content_hash, _params_hash

DEFAULT_VIDEO_EXTENSIONS = [".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv"]

# Default target height for image scaling
_DEFAULT_TARGET_HEIGHT = 360


def _scaled_bgr(frame_bgr, target_height):
    """Scale frame to target height maintaining aspect ratio."""
    h, w = frame_bgr.shape[:2]
    new_h = target_height
    new_w = max(1, int(w * new_h / h))
    return cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _b64_from_bgr(frame_bgr, target_height):
    """Scale frame, encode as JPEG base64."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    new_h = target_height
    new_w = max(1, int(pil_img.width * new_h / pil_img.height))
    pil_img = pil_img.resize((new_w, new_h), Image.LANCZOS)
    buffered = io.BytesIO()
    pil_img.save(buffered, format="JPEG", quality=80)
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def _send_decision_request(endpoint, payload, timeout, provider, api_key=""):
    """Send a decision request and return parsed JSON response."""
    headers = {"Content-Type": "application/json"}
    if provider == "openrouter" and api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode("utf-8", errors="replace")
        except Exception:
            body = "(unable to read error body)"
        if e.code == 401 and not api_key:
            print(f"OpenRouter request failed (401 Unauthorized): no API key set.", file=sys.stderr)
        elif e.code == 404:
            print(f"OpenRouter request failed (404 Not Found): {body}", file=sys.stderr)
        else:
            print(f"OpenRouter request failed ({e.code}): {body}", file=sys.stderr)
        print("Check your provider settings and model name, then try again.", file=sys.stderr)
        sys.exit(1)
    except urllib.error.URLError as e:
        print(f"Request failed: {e}. Check network connectivity.", file=sys.stderr)
        sys.exit(1)


def _retry_on_transient_error(func, *args, max_retries=5, max_wait=30, retry_delay=5, provider=None, api_key=None, **kwargs):
    """Retry a function call on transient HTTP errors or network issues."""
    for attempt in range(max_retries + 1):
        try:
            return func(*args, **kwargs)
        except urllib.error.HTTPError as e:
            body = "(unable to read error body)"
            try:
                body = e.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            if e.code in (401, 404):
                label = "OpenRouter" if provider == "openrouter" else "Ollama"
                if e.code == 401 and not api_key:
                    print(f"{label} request failed (401 Unauthorized): no API key set.", file=sys.stderr)
                elif e.code == 404:
                    print(f"{label} request failed (404 Not Found): {body}", file=sys.stderr)
                else:
                    print(f"{label} request failed ({e.code}): {body}", file=sys.stderr)
                print("Check your provider settings and model name, then try again.", file=sys.stderr)
                sys.exit(1)
            if e.code == 429:
                retry_after = None
                try:
                    retry_after = int(e.headers.get("Retry-After", 0))
                except (ValueError, TypeError):
                    pass
                delay = retry_after if retry_after and retry_after > 0 else retry_delay
                print(f"Rate limited ({e.code}). Retrying in {delay}s ({attempt + 1}/{max_retries})...", file=sys.stderr)
            elif e.code >= 500:
                delay = retry_delay
                print(f"Server error ({e.code}). Retrying in {delay}s ({attempt + 1}/{max_retries})...", file=sys.stderr)
            else:
                print(f"Request failed ({e.code}): {body}", file=sys.stderr)
                sys.exit(1)
            if attempt < max_retries:
                time.sleep(min(delay, max_wait))
            else:
                print(f"Max retries ({max_retries}) exceeded. Last error: {e.code} {body}", file=sys.stderr)
                sys.exit(1)
        except urllib.error.URLError as e:
            delay = retry_delay
            print(f"Network error: {e}. Retrying in {delay}s ({attempt + 1}/{max_retries})...", file=sys.stderr)
            if attempt < max_retries:
                time.sleep(min(delay, max_wait))
            else:
                print(f"Max retries ({max_retries}) exceeded. Last error: {e}", file=sys.stderr)
                sys.exit(1)
        except Exception as e:
            print(f"Request error: {e}", file=sys.stderr)
            sys.exit(1)
    print(f"Request failed after all retries.", file=sys.stderr)
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Debug script to replicate frame preparation and OpenRouter request process")
    parser.add_argument("video_path", help="Path to video file")
    parser.add_argument("--run-id", type=int, default=None, help="Run ID to inspect (from cache show)")
    parser.add_argument("--frame-index", type=int, nargs="+", default=None, help="Specific frame indices to sample")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save debug frames (default: ./debug_frames)")
    parser.add_argument("--save-frames", action="store_true", help="Save the prepared JPEG frames to disk")
    parser.add_argument("--dry-run", action="store_true", help="Only prepare frames, don't send to OpenRouter")
    parser.add_argument("--num-frames", type=int, default=5, help="Number of frames to sample (default: 5)")
    parser.add_argument("--config", type=str, default=None, help="Path to config.toml (default: ./config.toml)")
    args = parser.parse_args()

    # Load config
    if args.config:
        import tomllib
        with open(args.config, "rb") as f:
            cfg = tomllib.load(f)
    else:
        cfg = load_config()

    # Get settings from config
    provider = cfg.get("provider", "ollama")
    openrouter_api_key = cfg.get("openrouter_api_key", "") or os.environ.get("OPENROUTER_API_KEY", "")
    openrouter_model = cfg.get("openrouter_model", "perplexity/pplx-decider-v1.3")
    openrouter_endpoint = cfg.get("openrouter_endpoint", "https://openrouter.ai/api/alpha/decisions")
    openrouter_timeout = cfg.get("openrouter_timeout", 60)
    target_height = cfg.get("frame_scale_height", cfg.get("target_height", _DEFAULT_TARGET_HEIGHT))
    frame_sample_rate = cfg.get("frame_sample_rate", 1)
    state_template = cfg.get("state_template", "")
    questions_raw = cfg.get("questions", [])

    # Normalize questions
    from scs.cli import _normalize_questions
    questions = _normalize_questions(questions_raw)
    questions_json = json.dumps(questions, sort_keys=True, ensure_ascii=False)

    # Resolve video path
    video_path = os.path.abspath(args.video_path)
    if not os.path.isfile(video_path):
        print(f"Error: video file not found: {video_path}", file=sys.stderr)
        sys.exit(1)

    # Output directory for saved frames
    output_dir = args.output_dir or os.path.join(os.path.dirname(video_path), "debug_frames")
    os.makedirs(output_dir, exist_ok=True)

    # If run_id is given, get frames from cache
    if args.run_id is not None:
        cache_db = CacheDB(cfg.get("cache", "./.cache.db"))
        answers = cache_db.get_answers(args.run_id)
        cache_db.close()

        if not answers:
            print(f"Error: no answers found for run_id {args.run_id}", file=sys.stderr)
            sys.exit(1)

        # Get unique frame indices
        frame_indices = sorted(set(a["frame_index"] for a in answers))
        print(f"Run {args.run_id}: {len(frame_indices)} unique frames, {len(answers)} answer rows", file=sys.stderr)

        # Sample frames
        if len(frame_indices) > args.num_frames:
            step = len(frame_indices) // args.num_frames
            selected_indices = frame_indices[::step][:args.num_frames]
        else:
            selected_indices = frame_indices

        print(f"Selected {len(selected_indices)} frames to debug: {selected_indices}", file=sys.stderr)

        # Open video and extract frames
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Cannot open video {video_path}", file=sys.stderr)
            sys.exit(1)

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frames_to_send = []

        for fi in selected_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ret, frame_bgr = cap.read()
            if not ret:
                print(f"Warning: Cannot read frame {fi}", file=sys.stderr)
                continue

            ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            b64 = _b64_from_bgr(frame_bgr, target_height)
            frames_to_send.append((fi, ts, b64, video_path))

            # Save the frame for inspection
            if args.save_frames:
                ts_formatted = f"{int(ts)//3600:02d}:{int(ts)%3600//60:02d}:{int(ts)%60:02d}"
                out_path = os.path.join(output_dir, f"run{args.run_id}_f{fi}_{ts_formatted}.jpg")
                cv2.imwrite(out_path, frame_bgr)
                print(f"Saved frame: {out_path}", file=sys.stderr)

        cap.release()

    elif args.frame_index:
        # Use specific frame indices
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Cannot open video {video_path}", file=sys.stderr)
            sys.exit(1)

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frames_to_send = []

        for fi in args.frame_index:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ret, frame_bgr = cap.read()
            if not ret:
                print(f"Warning: Cannot read frame {fi}", file=sys.stderr)
                continue

            ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            b64 = _b64_from_bgr(frame_bgr, target_height)
            frames_to_send.append((fi, ts, b64, video_path))

            if args.save_frames:
                ts_formatted = f"{int(ts)//3600:02d}:{int(ts)%3600//60:02d}:{int(ts)%60:02d}"
                out_path = os.path.join(output_dir, f"f{fi}_{ts_formatted}.jpg")
                cv2.imwrite(out_path, frame_bgr)
                print(f"Saved frame: {out_path}", file=sys.stderr)

        cap.release()

    else:
        # Sample frames from the video using the same logic as scs analyze
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Cannot open video {video_path}", file=sys.stderr)
            sys.exit(1)

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        stride = max(1, int(fps * frame_sample_rate))

        print(f"Video: {video_path}", file=sys.stderr)
        print(f"Total frames: {total_frames}, FPS: {fps}, Stride: {stride}", file=sys.stderr)
        print(f"Target height: {target_height}", file=sys.stderr)
        print(f"Provider: {provider}", file=sys.stderr)
        print(f"Model: {openrouter_model}", file=sys.stderr)
        print(f"Questions: {[q['name'] for q in questions]}", file=sys.stderr)

        frames_to_send = []
        frame_index = 0
        saved_count = 0

        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            if frame_index % stride == 0:
                ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                b64 = _b64_from_bgr(frame_bgr, target_height)
                frames_to_send.append((frame_index, ts, b64, video_path))

                if args.save_frames:
                    ts_formatted = f"{int(ts)//3600:02d}:{int(ts)%3600//60:02d}:{int(ts)%60:02d}"
                    out_path = os.path.join(output_dir, f"f{frame_index}_{ts_formatted}.jpg")
                    cv2.imwrite(out_path, frame_bgr)
                    saved_count += 1

                if len(frames_to_send) >= args.num_frames:
                    break

            frame_index += 1

        cap.release()
        print(f"Sampled {len(frames_to_send)} frames ({saved_count} saved to {output_dir})", file=sys.stderr)

    if not frames_to_send:
        print("Error: No frames to process", file=sys.stderr)
        sys.exit(1)

    # Build the request payload (same as scs analyze)
    images = [b64 for _, _, b64, _ in frames_to_send]
    questions_payload = {}
    for q in questions:
        questions_payload[q["name"]] = {
            "type": "choice",
            "instructions": q["instructions"],
            "criteria": q["criteria"],
        }

    state_arr = []
    if state_template:
        state_arr.append(state_template)
    for img in images:
        state_arr.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img}"}})

    payload = {
        "model": openrouter_model,
        "state": state_arr,
        "questions": questions_payload,
    }

    print(f"\nSending {len(images)} frames to {openrouter_model}...", file=sys.stderr)
    print(f"Endpoint: {openrouter_endpoint}", file=sys.stderr)
    print(f"Payload questions: {list(questions_payload.keys())}", file=sys.stderr)
    print(f"State length: {len(state_arr)} items (1 text + {len(images)} images)", file=sys.stderr)

    if args.dry_run:
        print("\n--- DRY RUN: Not sending request ---", file=sys.stderr)
        print(f"Payload (truncated): {json.dumps(payload, indent=2)[:2000]}...", file=sys.stderr)
        sys.exit(0)

    # Send request
    def _do_request():
        req = urllib.request.Request(
            openrouter_endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {openrouter_api_key}" if openrouter_api_key else {},
            },
        )
        with urllib.request.urlopen(req, timeout=openrouter_timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    res_json = _retry_on_transient_error(
        _do_request,
        provider=provider,
        api_key=openrouter_api_key,
        max_retries=5,
        max_wait=30,
        retry_delay=5,
    )

    # Print raw response
    print("\n=== RAW RESPONSE ===", file=sys.stderr)
    print(json.dumps(res_json, indent=2), file=sys.stderr)

    # Parse and display answers
    answers = res_json.get("answers", {})
    print("\n=== PARSED ANSWERS ===", file=sys.stderr)
    for q in questions:
        qname = q["name"]
        q_ans = answers.get(qname, {})
        print(f"\n--- {qname} ---", file=sys.stderr)
        print(f"  Raw: {json.dumps(q_ans, indent=2)}", file=sys.stderr)

        probs = q_ans.get("probabilities", {}) if isinstance(q_ans, dict) else {}
        if isinstance(probs, dict):
            top_choice = None
            top_prob = 0.0
            for ch, p in sorted(probs.items(), key=lambda x: x[1], reverse=True):
                try:
                    pv = float(p)
                except (TypeError, ValueError):
                    pv = 0.0
                if top_choice is None or pv > top_prob:
                    top_prob = pv
                    top_choice = ch
                print(f"  {ch}: {pv:.4f}", file=sys.stderr)
            print(f"  => Top: {top_choice} ({top_prob:.4f})", file=sys.stderr)

            confidence = None
            if isinstance(q_ans, dict):
                for conf_key in ["confidence", "certainty", "score", "model_confidence"]:
                    if conf_key in q_ans:
                        try:
                            confidence = float(q_ans[conf_key])
                            break
                        except (TypeError, ValueError):
                            pass
            if confidence is not None:
                print(f"  Confidence: {confidence:.4f}", file=sys.stderr)
        else:
            print(f"  No probabilities found (type: {type(probs)})", file=sys.stderr)

    # Also show what scs would compute
    print("\n=== COMPARISON WITH SCS LOGIC ===", file=sys.stderr)
    for q in questions:
        qname = q["name"]
        q_ans = answers.get(qname, {})
        probs = q_ans.get("probabilities", {}) if isinstance(q_ans, dict) else {}
        if isinstance(probs, dict):
            top_choice = None
            top_prob = 0.0
            for ch, p in probs.items():
                try:
                    pv = float(p)
                except (TypeError, ValueError):
                    pv = 0.0
                if top_choice is None or pv > top_prob:
                    top_prob = pv
                    top_choice = ch
            confidence = None
            if isinstance(q_ans, dict):
                for conf_key in ["confidence", "certainty", "score", "model_confidence"]:
                    if conf_key in q_ans:
                        try:
                            confidence = float(q_ans[conf_key])
                            break
                        except (TypeError, ValueError):
                            pass
            print(f"{qname}: top={top_choice} ({top_prob:.0%}), conf={confidence}", file=sys.stderr)


if __name__ == "__main__":
    import io
    main()
