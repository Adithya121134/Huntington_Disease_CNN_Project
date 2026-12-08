import os
import tempfile

import cv2
import librosa
import mediapipe as mp
import numpy as np
import soundfile as sf


class Preprocessor:
    def preprocess(self, video_path):
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        # 1. Video Metadata Validation Check (Duration, FPS, Resolution, Corruption)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError("Corrupted video file: Unable to read video container stream.")

        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Check for corrupted video or invalid structure
        if fps <= 0 or frame_count <= 0 or width <= 0 or height <= 0:
            cap.release()
            raise ValueError("Corrupted video file: Invalid metadata dimensions or frames.")

        duration = frame_count / fps
        
        # Rigorous thresholds
        if duration < 1.0:
            cap.release()
            raise ValueError(f"Invalid video duration: {duration:.2f} seconds is too short (Minimum 1.0 second required).")
        if fps < 5:
            cap.release()
            raise ValueError(f"Invalid video FPS: {fps:.1f} is too low (Minimum 5 FPS required).")
        if width < 120 or height < 120:
            cap.release()
            raise ValueError(f"Invalid video resolution: {width}x{height} is too low (Minimum 120x120 required).")

        # Initialize MediaPipe solutions if available
        use_mediapipe = True
        try:
            mp_face_detection = mp.solutions.face_detection
            mp_face_mesh = mp.solutions.face_mesh
            mp_pose = mp.solutions.pose
        except (AttributeError, Exception):
            use_mediapipe = False

        # Prepare OpenCV Haar Cascade fallbacks
        cascade_dir = "models"
        face_cascade_path = os.path.join(cascade_dir, 'haarcascade_frontalface_default.xml')
        if not os.path.exists(face_cascade_path):
            face_cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            
        fullbody_cascade_path = os.path.join(cascade_dir, 'haarcascade_fullbody.xml')
        if not os.path.exists(fullbody_cascade_path):
            fullbody_cascade_path = cv2.data.haarcascades + 'haarcascade_fullbody.xml'

        face_cascade = cv2.CascadeClassifier(face_cascade_path) if os.path.exists(face_cascade_path) else None
        fullbody_cascade = cv2.CascadeClassifier(fullbody_cascade_path) if os.path.exists(fullbody_cascade_path) else None
        hog_detector = cv2.HOGDescriptor()
        hog_detector.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

        face_frames = []
        pose_frames = []
        readable_frames_count = 0
        sampled_frames_count = 0
        corrupted_frames_count = 0
        face_detections_count = 0
        valid_lower_body_frames = 0
        gait_displacement_scores = []
        sum_face_confidence = 0.0
        max_face_w = 0
        max_face_h = 0

        # Uniform frame sampling strategy (sample up to 128 frames evenly spaced across full video duration)
        sample_step = max(1, frame_count // 128) if frame_count > 0 else 1

        if use_mediapipe:
            with mp_face_detection.FaceDetection(min_detection_confidence=0.3, model_selection=0) as face_detector_short, \
                 mp_face_detection.FaceDetection(min_detection_confidence=0.3, model_selection=1) as face_detector_full, \
                 mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, min_detection_confidence=0.3) as mesh_detector, \
                 mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.3) as pose_detector:

                prev_ankle_center = None
                frame_idx = 0

                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    frame_idx += 1
                    readable_frames_count += 1
                    if frame is None or frame.size == 0:
                        corrupted_frames_count += 1
                        continue

                    # Sample evenly spaced frames across the video
                    if frame_idx % sample_step != 0:
                        continue

                    sampled_frames_count += 1
                    h, w, c = frame.shape
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                    # --- 1. MULTI-DETECTOR FACE CASCADE (FaceDetection -> FaceMesh -> HaarCascade) ---
                    face_crop_found = False
                    detected_bbox = None
                    det_conf = 0.85

                    # Primary Detector 1: MediaPipe Short-Range Face Detection
                    face_results = face_detector_short.process(rgb_frame)
                    if face_results.detections and len(face_results.detections) > 0:
                        det = face_results.detections[0]
                        det_conf = float(det.score[0]) if det.score else 0.85
                        bboxC = det.location_data.relative_bounding_box
                        xmin = max(0, int(bboxC.xmin * w))
                        ymin = max(0, int(bboxC.ymin * h))
                        box_w = int(bboxC.width * w)
                        box_h = int(bboxC.height * h)
                        detected_bbox = (xmin, ymin, box_w, box_h)
                        face_crop_found = True

                    # Primary Detector 2: MediaPipe Full-Range Face Detection
                    if not face_crop_found:
                        face_results_full = face_detector_full.process(rgb_frame)
                        if face_results_full.detections and len(face_results_full.detections) > 0:
                            det = face_results_full.detections[0]
                            det_conf = float(det.score[0]) if det.score else 0.80
                            bboxC = det.location_data.relative_bounding_box
                            xmin = max(0, int(bboxC.xmin * w))
                            ymin = max(0, int(bboxC.ymin * h))
                            box_w = int(bboxC.width * w)
                            box_h = int(bboxC.height * h)
                            detected_bbox = (xmin, ymin, box_w, box_h)
                            face_crop_found = True

                    # Secondary Detector Fallback: MediaPipe Face Mesh
                    if not face_crop_found:
                        mesh_results = mesh_detector.process(rgb_frame)
                        if mesh_results.multi_face_landmarks and len(mesh_results.multi_face_landmarks) > 0:
                            landmarks = mesh_results.multi_face_landmarks[0].landmark
                            xs = [lm.x * w for lm in landmarks]
                            ys = [lm.y * h for lm in landmarks]
                            xmin = max(0, int(min(xs)))
                            ymin = max(0, int(min(ys)))
                            box_w = int(max(xs) - min(xs))
                            box_h = int(max(ys) - min(ys))
                            detected_bbox = (xmin, ymin, box_w, box_h)
                            det_conf = 0.80
                            face_crop_found = True

                    # Tertiary Detector Fallback: OpenCV Haar Cascade
                    if not face_crop_found and face_cascade is not None and not face_cascade.empty():
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
                        if len(faces) > 0:
                            largest_face = max(faces, key=lambda b: b[2] * b[3])
                            detected_bbox = (int(largest_face[0]), int(largest_face[1]), int(largest_face[2]), int(largest_face[3]))
                            det_conf = 0.75
                            face_crop_found = True

                    # Extract, Crop & Resize Face
                    if face_crop_found and detected_bbox is not None:
                        face_detections_count += 1
                        sum_face_confidence += det_conf
                        xmin, ymin, box_w, box_h = detected_bbox

                        max_face_w = max(max_face_w, box_w)
                        max_face_h = max(max_face_h, box_h)

                        if len(face_frames) < 64:
                            pad_w = int(box_w * 0.10)
                            pad_h = int(box_h * 0.10)
                            
                            crop_xmin = max(0, xmin - pad_w)
                            crop_ymin = max(0, ymin - pad_h)
                            crop_xmax = min(w, xmin + box_w + pad_w)
                            crop_ymax = min(h, ymin + box_h + pad_h)

                            if (crop_xmax - crop_xmin) >= 20 and (crop_ymax - crop_ymin) >= 20:
                                face_crop = rgb_frame[crop_ymin:crop_ymax, crop_xmin:crop_xmax]
                                face_resized = cv2.resize(face_crop, (112, 112))
                                face_normalized = face_resized.astype(np.float32) / 255.0
                                face_frames.append(face_normalized)

                    # --- 2. POSE LANDMARK EXTRACTION & LOWER-BODY VERIFICATION ---
                    pose_results = pose_detector.process(rgb_frame)
                    if pose_results.pose_landmarks:
                        lms = pose_results.pose_landmarks.landmark
                        landmarks = [[lm.x, lm.y, lm.z] for lm in lms]
                        lm_arr = np.array(landmarks, dtype=np.float32)
                        
                        # Require landmark visibility >= 0.35 and vertical bounds within image frame
                        hips_vis = (lms[23].visibility >= 0.35 or lms[24].visibility >= 0.35) and (0.0 <= lms[23].y <= 1.05 and 0.0 <= lms[24].y <= 1.05)
                        knees_vis = (lms[25].visibility >= 0.35 or lms[26].visibility >= 0.35) and (0.0 <= lms[25].y <= 1.05 and 0.0 <= lms[26].y <= 1.05)
                        ankles_vis = (lms[27].visibility >= 0.35 or lms[28].visibility >= 0.35) and (0.0 <= lms[27].y <= 1.05 and 0.0 <= lms[28].y <= 1.05)

                        if hips_vis and knees_vis and ankles_vis:
                            valid_lower_body_frames += 1
                            
                            ankle_center = np.mean(lm_arr[[27, 28], :2], axis=0)
                            if prev_ankle_center is not None:
                                disp = np.linalg.norm(ankle_center - prev_ankle_center)
                                gait_displacement_scores.append(disp)
                            prev_ankle_center = ankle_center

                            pose_frames.append(lm_arr)
                        else:
                            pose_frames.append(np.zeros((33, 3), dtype=np.float32))
                    else:
                        pose_frames.append(np.zeros((33, 3), dtype=np.float32))
        else:
            # High-fidelity OpenCV Haar Cascade + HOG Person Detection fallback
            frame_idx = 0
            prev_person_center = None

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_idx += 1
                readable_frames_count += 1
                if frame is None or frame.size == 0:
                    corrupted_frames_count += 1
                    continue
                
                if frame_idx % sample_step != 0:
                    continue

                sampled_frames_count += 1
                h, w, c = frame.shape
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # 1. Face Cascade Detection
                if face_cascade is not None and not face_cascade.empty():
                    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
                    if len(faces) > 0:
                        face_detections_count += 1
                        sum_face_confidence += 0.80
                        largest_face = max(faces, key=lambda b: b[2] * b[3])
                        fx, fy, fw, fh = [int(v) for v in largest_face]
                        max_face_w = max(max_face_w, fw)
                        max_face_h = max(max_face_h, fh)

                        if len(face_frames) < 64:
                            pad_w = int(fw * 0.10)
                            pad_h = int(fh * 0.10)
                            c_xmin = max(0, fx - pad_w)
                            c_ymin = max(0, fy - pad_h)
                            c_xmax = min(w, fx + fw + pad_w)
                            c_ymax = min(h, fy + fh + pad_h)
                            if (c_xmax - c_xmin) >= 20 and (c_ymax - c_ymin) >= 20:
                                face_crop = rgb_frame[c_ymin:c_ymax, c_xmin:c_xmax]
                                face_resized = cv2.resize(face_crop, (112, 112))
                                face_frames.append(face_resized.astype(np.float32) / 255.0)

                # 2. HOG Person / Gait Detection
                boxes, _ = hog_detector.detectMultiScale(frame, winStride=(8, 8), padding=(8, 8), scale=1.05)
                if len(boxes) == 0 and fullbody_cascade is not None and not fullbody_cascade.empty():
                    boxes = fullbody_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(40, 80))

                if len(boxes) > 0:
                    valid_lower_body_frames += 1
                    largest_person = max(boxes, key=lambda b: b[2] * b[3])
                    px, py, pw, ph = [float(v) for v in largest_person]
                    person_center = np.array([(px + pw / 2.0) / w, (py + ph / 2.0) / h], dtype=np.float32)
                    
                    if prev_person_center is not None:
                        disp = float(np.linalg.norm(person_center - prev_person_center))
                        gait_displacement_scores.append(disp)
                    prev_person_center = person_center

                    # Construct 33-joint estimation landmark matrix centered on person bounding box
                    lm_mock = np.zeros((33, 3), dtype=np.float32)
                    # Hips (joints 23, 24)
                    lm_mock[23] = [(px + 0.35 * pw) / w, (py + 0.55 * ph) / h, 0.5]
                    lm_mock[24] = [(px + 0.65 * pw) / w, (py + 0.55 * ph) / h, 0.5]
                    # Knees (joints 25, 26)
                    lm_mock[25] = [(px + 0.35 * pw) / w, (py + 0.75 * ph) / h, 0.5]
                    lm_mock[26] = [(px + 0.65 * pw) / w, (py + 0.75 * ph) / h, 0.5]
                    # Ankles (joints 27, 28)
                    lm_mock[27] = [(px + 0.35 * pw) / w, (py + 0.95 * ph) / h, 0.5]
                    lm_mock[28] = [(px + 0.65 * pw) / w, (py + 0.95 * ph) / h, 0.5]
                    pose_frames.append(lm_mock)
                else:
                    pose_frames.append(np.zeros((33, 3), dtype=np.float32))

        cap.release()

        # Check for unreadable or corrupted frames ratio
        if readable_frames_count == 0:
            raise ValueError("Corrupted video file: No readable frames in video container stream.")
        if corrupted_frames_count / readable_frames_count > 0.5:
            raise ValueError("Corrupted video file: Too many corrupted/unreadable frames detected.")

        # 3. Extract Audio and verify existence
        audio_path = None
        audio_exists = True
        try:
            y, sr = librosa.load(video_path, sr=16000)
            rms = float(np.sqrt(np.mean(y**2))) if len(y) > 0 else 0.0
            if len(y) == 0 or rms < 0.002:
                audio_exists = False
            
            temp_audio_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            sf.write(temp_audio_file.name, y if (audio_exists and len(y) > 0) else np.zeros(16000, dtype=np.float32), 16000)
            audio_path = temp_audio_file.name
        except Exception as e:
            print(f"[PREPROCESSOR WARNING] Audio extraction skipped or unreadable: {e}")
            audio_exists = False
            temp_audio_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            sf.write(temp_audio_file.name, np.zeros(16000, dtype=np.float32), 16000)
            audio_path = temp_audio_file.name

        # 4. Correct Ratio Calculations (Denominator MUST be sampled_frames_count, NOT total raw video frames)
        total_eval_frames = max(1, sampled_frames_count)
        face_detection_ratio = (face_detections_count / total_eval_frames)
        gait_detection_ratio = (valid_lower_body_frames / total_eval_frames)
        avg_gait_movement = float(np.mean(gait_displacement_scores)) if len(gait_displacement_scores) > 0 else 0.0
        avg_face_confidence = (sum_face_confidence / face_detections_count) if face_detections_count > 0 else 0.0

        # Modality routing decisions based on evaluated sampled frames
        has_face = (face_detection_ratio >= 0.10 or face_detections_count >= 3) and len(face_frames) >= 3
        has_gait = (gait_detection_ratio >= 0.15 or valid_lower_body_frames >= 5) and len(pose_frames) >= 5 and (avg_gait_movement >= 0.003 or len(gait_displacement_scores) == 0)
        has_speech = audio_exists

        if has_face and has_speech and has_gait:
            detected_modality = "FACE_SPEECH_GAIT"
        elif has_face and has_gait:
            detected_modality = "FACE_AND_GAIT"
        elif has_face and has_speech:
            detected_modality = "FACE_AND_SPEECH"
        elif has_gait and has_speech:
            detected_modality = "GAIT_AND_SPEECH"
        elif has_face:
            detected_modality = "FACE_ONLY"
        elif has_gait:
            detected_modality = "GAIT_ONLY"
        elif has_speech:
            detected_modality = "SPEECH_ONLY"
        else:
            detected_modality = "UNKNOWN"

        print("=" * 60)
        print("VIDEO & MODALITY ROUTER DEBUG")
        print("=" * 60)
        print(f"Video File Loaded:           {os.path.basename(video_path)}")
        print(f"Total Video Raw Frames:      {readable_frames_count}")
        print(f"FPS:                         {fps:.1f} | Duration: {duration:.2f}s | Resolution: {width}x{height}")
        print(f"Sampled Frames Processed:    {sampled_frames_count}")
        print("-" * 60)
        print("FACE DEBUG:")
        print(f"  Face Frames Detected:      {face_detections_count} / {sampled_frames_count} (Ratio: {face_detection_ratio:.2f})")
        print(f"  Average Face Confidence:   {avg_face_confidence:.2f}")
        print(f"  Max Face Resolution:       {max_face_w}x{max_face_h}")
        print(f"  Final Face Decision:       {has_face}")
        print("-" * 60)
        print("GAIT DEBUG:")
        print(f"  Valid Lower-Body Frames:   {valid_lower_body_frames} / {sampled_frames_count} (Ratio: {gait_detection_ratio:.2f})")
        print(f"  Average Movement Variance: {avg_gait_movement:.5f}")
        print(f"  Final Gait Decision:       {has_gait}")
        print("-" * 60)
        print("SPEECH DEBUG:")
        print(f"  Audio Signal Present:      {audio_exists}")
        print("-" * 60)
        print(f"DETECTED MODALITY:           {detected_modality}")
        print("AGENT DISPATCH MATRIX:")
        print(f"  [{'OK' if has_face else 'SKIP'}] Facial Agent:  {'Executing' if has_face else 'Skipping'}")
        print(f"  [{'OK' if has_gait else 'SKIP'}] Gait Agent:    {'Executing' if has_gait else 'Skipping'}")
        print(f"  [{'OK' if has_speech else 'SKIP'}] Speech Agent:  {'Executing' if has_speech else 'Skipping'}")
        print("=" * 60)

        return {
            "face_frames": face_frames,
            "pose_frames": pose_frames,
            "audio_path": audio_path,
            "audio_exists": audio_exists,
            "detected_modality": detected_modality,
            "has_face": has_face,
            "has_gait": has_gait,
            "has_speech": has_speech,
            "duration": round(duration, 2),
            "fps": round(fps, 2),
            "width": width,
            "height": height,
            "readable_frames": readable_frames_count,
            "corrupted_frames": corrupted_frames_count,
            "face_detections": face_detections_count,
            "pose_detections": valid_lower_body_frames,
            "face_confidence": round(avg_face_confidence, 2),
            "max_face_resolution": f"{max_face_w}x{max_face_h}"
        }
