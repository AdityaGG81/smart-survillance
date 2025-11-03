#!/usr/bin/env python3
"""
face_tool.py

Simple tool to:
1) capture known faces from webcam
2) encode known faces to encodings.pickle
3) run live detection and label known/unknown, saving unknown images

Usage:
	python3 face_tool.py
"""

import os
import cv2
import time
import pickle
import argparse
import face_recognition
import numpy as np
from datetime import datetime
from pathlib import Path

DATA_DIR = Path("known_faces")
ENC_FILE = Path("encodings.pickle")
UNKNOWN_DIR = Path("unknowns")
KNOWN_DETECTED_DIR = Path("known_detected")
LOG_FILE = Path("unknown_log.csv")

def ensure_dirs():
	DATA_DIR.mkdir(exist_ok=True)
	UNKNOWN_DIR.mkdir(exist_ok=True)
	KNOWN_DETECTED_DIR.mkdir(exist_ok=True)

def capture_known(name: str, num_images: int = 10, delay: float = 1.0):
	"""
	Capture multiple photos of a known person from webcam and store under known_faces/<name>/
	Press 'c' to capture manually or wait delay seconds between auto captures.
	Press 'q' to quit early.
	"""
	person_dir = DATA_DIR / name
	person_dir.mkdir(parents=True, exist_ok=True)
	cap = cv2.VideoCapture(0)
	if not cap.isOpened():
		print("ERROR: Could not open webcam.")
		return
	print(f"[INFO] Capturing {num_images} images for '{name}'. Press 'c' to capture manually, 'q' to quit.")
	count = 0
	while count < num_images:
		ret, frame = cap.read()
		if not ret:
			print("ERROR: Frame read failed.")
			break
		cv2.putText(frame, f"Capture {count+1}/{num_images} - Press 'c' or wait {delay}s", (10,30),
					cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
		cv2.imshow("Capture Known Face (press q to quit)", frame)
		key = cv2.waitKey(int(delay*1000)) & 0xFF
		if key == ord("c"):  # manual capture
			fname = person_dir / f"{name}_{int(time.time())}.jpg"
			cv2.imwrite(str(fname), frame)
			print(f"[INFO] Saved {fname}")
			count += 1
		elif key == ord("q"):
			print("[INFO] Quit capture early.")
			break
		else:
			# if no key pressed, auto-capture after delay
			fname = person_dir / f"{name}_{int(time.time())}.jpg"
			cv2.imwrite(str(fname), frame)
			print(f"[INFO] Auto-saved {fname}")
			count += 1
	cap.release()
	cv2.destroyAllWindows()
	print("[INFO] Capture session ended.")

def encode_known_faces(tolerance=0.5):
	"""
	Walk known_faces/ folder, encode the first face found in each image,
	and save all encodings + names into encodings.pickle
	"""
	known_encodings = []
	known_names = []
	image_files = list(DATA_DIR.rglob("*.jpg")) + list(DATA_DIR.rglob("*.png"))
	if not image_files:
		print("[WARN] No images found in known_faces/. Capture some first.")
		return
	print(f"[INFO] Found {len(image_files)} images. Encoding...")
	for img_path in image_files:
		try:
			image = face_recognition.load_image_file(str(img_path))
			encs = face_recognition.face_encodings(image)
			if len(encs) == 0:
				print(f"[WARN] No face found in {img_path}, skipping.")
				continue
			enc = encs[0]
			name = img_path.parent.name  # folder name = person's name
			known_encodings.append(enc)
			known_names.append(name)
			print(f"[OK] Encoded {img_path} as {name}")
		except Exception as e:
			print(f"[ERR] Failed to process {img_path}: {e}")
	if known_encodings:
		data = {"encodings": known_encodings, "names": known_names}
		with open(ENC_FILE, "wb") as f:
			pickle.dump(data, f)
		print(f"[INFO] Saved encodings to {ENC_FILE} ({len(known_encodings)} faces).")
	else:
		print("[WARN] No faces encoded. Check your known_faces images.")

def run_detection(tolerance=0.5, resize_scale=0.5, save_captures=True, detection_cooldown=3.0):
	"""
	Run live webcam detection. When a face is detected:
	1. Captures the frame
	2. Analyzes if it's known or unknown
	3. Saves to appropriate folder with timestamp
	Press 'q' to quit.
	"""
	if not ENC_FILE.exists():
		print("[ERR] encodings.pickle not found. Run encoding step first.")
		return
	with open(ENC_FILE, "rb") as f:
		data = pickle.load(f)
	known_encodings = data["encodings"]
	known_names = data["names"]

	cap = cv2.VideoCapture(0)
	if not cap.isOpened():
		print("ERROR: Could not open webcam.")
		return

	print("[INFO] Starting detection. Press 'q' to quit.")
	print(f"[INFO] Detection cooldown: {detection_cooldown} seconds between captures")
	ensure_dirs()
	
	last_capture_time = {}  # Track last capture time per person
	face_detected = False
	
	while True:
		ret, frame = cap.read()
		if not ret:
			break
		
		# resize for speed
		small_frame = cv2.resize(frame, (0,0), fx=resize_scale, fy=resize_scale)
		rgb_small = small_frame[:, :, ::-1]  # BGR to RGB

		# Detect faces and encode them
		face_locations = face_recognition.face_locations(rgb_small)
		face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

		current_time = time.time()
		
		for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
			# scale back to original frame coordinates
			top = int(top / resize_scale)
			right = int(right / resize_scale)
			bottom = int(bottom / resize_scale)
			left = int(left / resize_scale)

			# Compare with known faces
			matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=tolerance)
			name = "Unknown"
			
			if True in matches:
				# choose the known face with smallest distance
				distances = face_recognition.face_distance(known_encodings, face_encoding)
				best_idx = np.argmin(distances)
				name = known_names[best_idx]

			# Check cooldown before capturing
			should_capture = False
			if name not in last_capture_time:
				should_capture = True
			elif current_time - last_capture_time[name] >= detection_cooldown:
				should_capture = True

			# Capture and analyze
			if should_capture and save_captures:
				ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]  # milliseconds
				
				if name == "Unknown":
					fname = UNKNOWN_DIR / f"unknown_{ts}.jpg"
					cv2.imwrite(str(fname), frame)
					# Append to log
					with open(LOG_FILE, "a") as logf:
						logf.write(f"{ts},Unknown,{fname}\n")
					print(f"[ALERT] Unknown face detected and captured: {fname}")
				else:
					fname = KNOWN_DETECTED_DIR / f"{name}_{ts}.jpg"
					cv2.imwrite(str(fname), frame)
					print(f"[INFO] Known person '{name}' detected and captured: {fname}")
				
				last_capture_time[name] = current_time

			# Draw box and label
			color = (0,255,0) if name != "Unknown" else (0,0,255)
			cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
			cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
			cv2.putText(frame, name, (left + 6, bottom - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

		# Show status
		status = f"Faces detected: {len(face_locations)}"
		cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
		
		cv2.imshow("Face Detection (q to quit)", frame)
		if cv2.waitKey(1) & 0xFF == ord("q"):
			break

	cap.release()
	cv2.destroyAllWindows()
	print("[INFO] Detection ended.")

def main_menu():
	ensure_dirs()
	parser = argparse.ArgumentParser(description="Face recognition helper tool")
	parser.add_argument("--mode", choices=["capture","encode","detect"], help="Run a specific mode directly")
	parser.add_argument("--cooldown", type=float, default=3.0, help="Seconds between captures for same person")
	args = parser.parse_args()

	if args.mode == "capture":
		name = input("Enter person's name (no spaces): ").strip()
		n = input("How many images to capture [10]: ").strip() or "10"
		capture_known(name, int(n))
		return
	if args.mode == "encode":
		encode_known_faces()
		return
	if args.mode == "detect":
		run_detection(detection_cooldown=args.cooldown)
		return

	# interactive menu
	while True:
		print("\n==== Face Tool Menu ====")
		print("1) Capture known person images")
		print("2) Encode/Train known faces")
		print("3) Run live detection")
		print("4) Quit")
		choice = input("Choose an option: ").strip()
		if choice == "1":
			name = input("Enter person's name (no spaces): ").strip()
			n = input("How many images to capture [10]: ").strip() or "10"
			capture_known(name, int(n))
		elif choice == "2":
			encode_known_faces()
		elif choice == "3":
			cooldown = input("Detection cooldown in seconds [3.0]: ").strip() or "3.0"
			run_detection(detection_cooldown=float(cooldown))
		elif choice == "4":
			print("Exiting.")
			break
		else:
			print("Invalid choice.")

if __name__ == "__main__":
	main_menu()