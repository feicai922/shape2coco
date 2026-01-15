# Shape2Coco

这是一个用于将遥感影像（TIF/JPG）和对应的 Shapefile (SHP) 矢量标注文件转换为 **COCO 实例分割格式** 数据集的 Python 工具。特别针对建筑提取任务进行了优化，支持大图自动切片、Padding 以及数据集自动划分。

## 📁 推荐文件结构

在运行脚本前，请按照以下结构组织你的原始数据，以便脚本能够自动配对：

```bash
ROOT PATH
├── imgs/
│   ├── area_1/
│   │   ├── area_1-map1.tif
│   │   └── area_1-map2.tif
│   └── area_2/
│       └── area_2-map1.tif
└── shp/
    ├── area_1/
    │   └── area_1.shp  (包含对应的矢量标注)
    └── area_2/
        └── area_2.shp
```

## ✨ 核心功能

- **自动配对**：根据子目录名称自动匹配影像和矢量图层。
- **智能切片**：支持设置 `TILE_SIZE`（切片大小）和 `STRIDE`（步长），支持重叠切片（Sliding Window）。
- **坐标转换**：利用 `rasterio` 的仿射变换将地理坐标（World Coords）精准转换为像素坐标（Pixel Coords）。
- **自动清洗**：过滤面积过小或超出边界的标注，确保数据质量。
- **数据集划分**：自动将切片划分为 `train` (81%)、`val` (9%)、`test` (10%)。
- **支持中文**：集成了支持 Unicode 路径的图像读写函数，避免路径含有中文时报错。

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install opencv-python numpy shapely fiona rasterio geopandas scikit-learn tqdm
```

### 2. 配置路径

在脚本 `run_tiling_and_split.py` 中修改根目录：

```python
ROOT = r'D:\Code\DataSet\qdn'
TILE_SIZE = 512  # 切片尺寸
STRIDE = 512     # 步长 (与尺寸相同则无重叠)
```

### 3. 运行转换

```bash
python shape2coco.py
```

### 4. 可视化

```bash
python vis.py
```

## 📊 输出结果

脚本运行完成后，将在 `coco_dataset` 文件夹下生成以下内容：

- `train/`, `val/`, `test/`: 存放 `.tif` 切片图片。
- `instances_train.json`: 标准 COCO 格式训练集标注。
- `instances_val.json`: 标准 COCO 格式验证集标注。
- `instances_test.json`: 标准 COCO 格式测试集标注。

## 🛠 技术细节

- **Padding**: 对于影像边缘不足 `512x512` 的部分，程序会自动填充黑边（像素值为 0），确保所有输入模型的数据维度一致。
- **Geometry Cleaning**: 自动处理 `MultiPolygon` 类型，将其拆解为独立的 `Polygon` 记录，并剔除无效几何体。