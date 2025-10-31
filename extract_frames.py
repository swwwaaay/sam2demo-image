import cv2, os
from tqdm import tqdm

video_path = r"E:\微信文件夹\xwechat_files\wxid_0yj0j3i1de8b22_9bdd\msg\video\2025-10\8659718816094cfbae6c14a152dff93f.mp4"
output_dir = r"F:\FYP\10.30\Semi_supervised_annotation_with_SAM2-main\frames_people"

os.makedirs(output_dir, exist_ok=True)

cap = cv2.VideoCapture(video_path)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

for i in tqdm(range(total), desc="Extracting frames"):
    ret, frame = cap.read()
    if not ret:
        break
    cv2.imwrite(os.path.join(output_dir, f"frame_{i:05d}.jpg"), frame)

cap.release()
print("提取完成！帧已保存到:", output_dir)
