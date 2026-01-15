import json
import os
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import random
from tqdm import tqdm

# ================= 配置 =================
OUTPUT_DIR = r"D:\Code\DataSet\qdn\coco_dataset"
VIS_SAVE_DIR = os.path.join(OUTPUT_DIR, "visualizations_clean")

def visualize_coco_samples(set_name, num_samples=20):
    json_path = os.path.join(OUTPUT_DIR, f"instances_{set_name}.json")
    img_dir = os.path.join(OUTPUT_DIR, set_name)
    save_path_root = os.path.join(VIS_SAVE_DIR, set_name)
    os.makedirs(save_path_root, exist_ok=True)

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    sample_images = random.sample(data['images'], min(num_samples, len(data['images'])))

    for img_info in tqdm(sample_images, desc="Visualizing"):
        img_path = os.path.join(img_dir, img_info['file_name'])
        image = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None: continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 创建无边框画布
        fig = plt.figure(figsize=(10, 10), frameon=False)
        ax = plt.Axes(fig, [0., 0., 1., 1.])
        ax.set_axis_off()
        fig.add_axes(ax)
        
        ax.imshow(image)
        
        anns = [a for a in data['annotations'] if a['image_id'] == img_info['id']]
        for ann in anns:
            color = [random.random() for _ in range(3)]
            for seg in ann['segmentation']:
                poly = np.array(seg).reshape((-1, 2))
                ax.add_patch(patches.Polygon(poly, closed=True, facecolor=color, alpha=0.4))
                ax.add_patch(patches.Polygon(poly, closed=True, edgecolor=color, fill=False, linewidth=1.5))
        
        # 保存纯净图
        save_filename = os.path.join(save_path_root, f"vis_{img_info['file_name']}.png")
        plt.savefig(save_filename, pad_inches=0)
        plt.close(fig)

if __name__ == "__main__":
    visualize_coco_samples("test", num_samples=100)