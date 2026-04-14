import cv2
import os

def extract_frames(video_path, output_dir, fps_target=3):
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = int(video_fps / fps_target)
    
    frame_count = 0
    saved_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % frame_interval == 0:
            cv2.imwrite(f"{output_dir}/frame_{saved_count:06d}.jpg", frame)
            saved_count += 1
        frame_count += 1
    
    cap.release()
    print(f"{video_path}: 共抽取 {saved_count} 帧")

# 执行抽帧
base = r"C:\Users\hanyu\Desktop\wildfire2\data"
extract_frames(f"{base}/mov/3-WhiteHot.mov", f"{base}/frames/WhiteHot", fps_target=3)
extract_frames(f"{base}/mov/4-GreenHot.mov", f"{base}/frames/GreenHot", fps_target=3)
extract_frames(f"{base}/mov/5-Thermal_Fusion.mov", f"{base}/frames/Fusion", fps_target=3)