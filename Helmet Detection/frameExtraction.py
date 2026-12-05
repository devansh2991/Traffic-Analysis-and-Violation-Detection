import cv2
import os

video_path = "../Videos/4.mp4"
output_dir = "Data"

os.makedirs(output_dir, exist_ok=True)

vid = cv2.VideoCapture(video_path)

fps = vid.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30

frame_interval = int(fps * 3)  # 5 seconds

frame_count = 275
saved = 275

while True:

    success, frame = vid.read()

    if not success:
        break

    if frame_count % frame_interval == 0:

        filename = f"{output_dir}/frame_{saved}.jpg"
        cv2.imwrite(filename, frame)

        print(f"Saved: {filename}")
        saved += 1

    frame_count += 1

vid.release()

print(f"Total frames saved: {saved}")