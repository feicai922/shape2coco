import os
import cv2
import json
import fiona
import rasterio
import numpy as np
import random
from shapely.geometry import shape, box
from shapely.affinity import translate
from shapely.ops import transform as shapely_transform
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ================= 配置 =================
ROOT = r'D:\Code\DataSet\qdn'
IMG_DIR = os.path.join(ROOT, 'imgs')
SHP_DIR = os.path.join(ROOT, 'shp')
OUTPUT_DIR = os.path.join(ROOT, 'coco_dataset')

TILE_SIZE = 512
STRIDE = 512
MIN_INTER_AREA = 5

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ================= 工具函数 =================
def get_data_pairs():
    pairs = []
    if not os.path.exists(SHP_DIR):
        print(f"提示：SHP目录不存在 -> {SHP_DIR}")
        return pairs
    
    for sub_id in os.listdir(SHP_DIR):
        shp_sub_dir = os.path.join(SHP_DIR, sub_id)
        img_sub_dir = os.path.join(IMG_DIR, sub_id)
        if not os.path.isdir(shp_sub_dir): continue
        
        shp_path = os.path.join(shp_sub_dir, f"{sub_id}.shp")
        if not os.path.exists(shp_path) or not os.path.exists(img_sub_dir): continue
        
        for img_name in os.listdir(img_sub_dir):
            if img_name.lower().endswith(('.tif', '.tiff', '.png', '.jpg')) and img_name.startswith(f"{sub_id}-"):
                pairs.append((os.path.join(img_sub_dir, img_name), shp_path))
    print(f"最终找到有效大图配对数：{len(pairs)}")
    return pairs

def world_to_pixel(geom, transform):
    inv = ~transform
    return shapely_transform(lambda x, y: inv * (x, y), geom)

def cv2_imwrite_unicode(path, img):
    """支持中文路径和文件名的写入函数"""
    ext = os.path.splitext(path)[1]
    res, nparray = cv2.imencode(ext, img)
    if res:
        with open(path, 'wb') as f:
            f.write(nparray)

# ================= 核心流程 =================
def run_tiling_and_split(pairs):
    # 第一步：保存切片到统一的临时目录
    temp_img_dir = os.path.join(OUTPUT_DIR, "all_images")
    os.makedirs(temp_img_dir, exist_ok=True)
    
    all_tiles_info = [] # 存储所有切片数据信息
    global_ann_id = 0

    print("🚀 开始全量切分图片...")
    for img_path, shp_path in tqdm(pairs, desc="Tiling Images"):
        orig_name = os.path.splitext(os.path.basename(img_path))[0]
        with rasterio.open(img_path) as src:
            transform = src.transform
            img = src.read().transpose(1, 2, 0)
        
        if img.shape[2] > 3: img = img[:, :, :3]
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        H, W = img.shape[:2]

        # 转换SHP到像素坐标
        pixel_geoms = [world_to_pixel(shape(f["geometry"]), transform) 
                       for f in fiona.open(shp_path) if shape(f["geometry"]).is_valid]

        for y in range(0, H, STRIDE):
            for x in range(0, W, STRIDE):
                h, w = min(TILE_SIZE, H - y), min(TILE_SIZE, W - x)
                clip = box(x, y, x + w, y + h)
                
                tile_anns = []
                for g in pixel_geoms:
                    if not g.intersects(clip): continue
                    try:
                        inter = g.intersection(clip)
                        if inter.is_empty or inter.area < MIN_INTER_AREA: continue
                        local = translate(inter, xoff=-x, yoff=-y)
                        
                        polys = [local] if local.geom_type == "Polygon" else (list(local.geoms) if local.geom_type == "MultiPolygon" else [])
                        for p in polys:
                            if p.area < 2: continue
                            coords = np.array(p.exterior.coords).ravel().tolist()
                            if len(coords) < 6: continue
                            tile_anns.append({
                                "category_id": 1, 
                                "segmentation": [coords], 
                                "area": float(p.area),
                                "bbox": [float(p.bounds[0]), float(p.bounds[1]), float(p.bounds[2]-p.bounds[0]), float(p.bounds[3]-p.bounds[1])],
                                "iscrowd": 0
                            })
                    except: continue

                # 如果没有建筑标注，跳过该切片（可选，根据需求保留或删除）
                if not tile_anns: continue

                # 提取切片并 Padding
                tile = img[y:y+h, x:x+w]
                if h < TILE_SIZE or w < TILE_SIZE:
                    tile = np.pad(tile, ((0, TILE_SIZE - h), (0, TILE_SIZE - w), (0, 0)), mode='constant', constant_values=0)

                # 保存切片文件
                tile_name = f"{orig_name}__x{x}_y{y}.tif"
                save_path = os.path.join(temp_img_dir, tile_name)
                cv2_imwrite_unicode(save_path, tile)

                # 记录信息用于后续划分
                all_tiles_info.append({
                    "file_name": tile_name,
                    "annotations": tile_anns
                })

    # 第二步：划分数据集（对切片进行划分）
    print(f"\n📦 切分完成，总计获得有效切片: {len(all_tiles_info)}")
    train_val, test_info = train_test_split(all_tiles_info, test_size=0.1, random_state=42)
    train_info, val_info = train_test_split(train_val, test_size=0.1, random_state=42)

    # 第三步：组织COCO格式并导出
    def export_coco_subset(subset_info, set_name):
        subset_img_dir = os.path.join(OUTPUT_DIR, set_name)
        os.makedirs(subset_img_dir, exist_ok=True)
        
        coco = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "building"}]}
        ann_id = 0
        
        for idx, item in enumerate(subset_info):
            # 将图片从临时目录移动到子集目录
            old_path = os.path.join(temp_img_dir, item["file_name"])
            new_path = os.path.join(subset_img_dir, item["file_name"])
            if os.path.exists(old_path):
                os.rename(old_path, new_path)
            
            coco["images"].append({
                "id": idx, 
                "file_name": item["file_name"], 
                "width": TILE_SIZE, 
                "height": TILE_SIZE
            })
            
            for ann in item["annotations"]:
                ann.update({"id": ann_id, "image_id": idx})
                coco["annotations"].append(ann)
                ann_id += 1
        
        with open(os.path.join(OUTPUT_DIR, f"instances_{set_name}.json"), "w", encoding="utf-8") as f:
            json.dump(coco, f, ensure_ascii=False, indent=4)
        print(f"✅ {set_name} 导出完成: {len(subset_info)} 张图片")

    export_coco_subset(train_info, "train")
    export_coco_subset(val_info, "val")
    export_coco_subset(test_info, "test")

    # 清理临时目录
    if os.path.exists(temp_img_dir) and not os.listdir(temp_img_dir):
        os.rmdir(temp_img_dir)

# ================= 运行 =================
if __name__ == "__main__":
    pairs = get_data_pairs()
    if not pairs:
        print("❌ 未找到数据，请检查 D:\Code\DataSet\qdn 路径下的 imgs 和 shp 结构")
    else:
        run_tiling_and_split(pairs)
        print("\n🎉 全部处理完成！")