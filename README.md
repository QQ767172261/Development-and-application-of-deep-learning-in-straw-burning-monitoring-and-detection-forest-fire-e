
---深度学习在秸秆焚烧监测检测、森林火灾预警、环保监管等AI系统开发及应用 YOLOV8模型训练无人机秸秆焚烧火灾检测监测数据集
@[toc]
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a9a9414149844b1898eb0a8b2a126afb.png)

### **无人机视角秸秆焚烧识别数据集（目标检测 + 分类）**

| 项目 | 内容 |
|------|------|
| **数据集名称** | 无人机视角秸秆焚烧识别目标检测+分类数据集 |
| **无人机型号** | DJI Mini 2 |
| **图像总数** | 8,600 张 |
| **图片分辨率** | 512 × 512 像素 |
| **采集高度** | 40 ~ 90 米 |
| **采集角度** | 30° ~ 90°（倾斜至垂直视角） |
| **总内存大小** | 3.73 GB |
| **数据类型** | 原始图片 + 目标检测标签 + 已分类图片 |
| **任务类型** | 目标检测、图像分类（火灾/非火灾） |
| **标注格式** | 目标检测标签（如YOLO `.txt` 或 VOC `.xml` 格式） |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/27c7d3991bba4951a9d66cbf1397c610.png)

### **数据分类统计表**

| 类别 | 图像数量 | 说明 |
|------|----------|------|
| **火灾场景（正样本）** | 5,000 张 | 包含明火、烟雾等焚烧现象 |
| **非火灾场景（负样本）** | 3,600 张 | 正常农田、无火无烟场景，用于分类任务 |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/17d142e43e5c4813a5af9cab2cd02b9d.png)

### **目标检测标注信息**

| 项目 | 内容 |
|------|------|
| **标注图像数量** | 4,500 张（含“火”类目标） |
| **未标注图像数量** | 4,100 张（主要为非火灾图像或无可见火点） |
| **检测类别** | 火（fire） |
| **标注文件数量** | 4,500 个（每个对应一张标注图像） |

> 注：并非所有火灾图像都有边界框标注，仅 4,500 张进行了目标检测标注。

---

### **数据用途说明**

- ✅ **目标检测**：可用于训练 YOLO、SSD 等模型识别“火”区域。
- ✅ **图像分类**：可用于训练分类模型判断是否发生焚烧（火灾 vs 非火灾）。
- ✅ **多角度真实场景**：覆盖不同高度和角度，贴近实际无人机巡检应用。
- ✅ **高实用性**：适用于秸秆焚烧监测、森林火灾预警、环保监管等AI系统开发。

--- 

![> 该数据集可直接用于深度学习模型训练，支持目标检测与图像分类双任务。](https://i-blog.csdnimg.cn/direct/f37d39a1ca6341e090d0cb78a5273b3a.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/bd983fb1fea34e6b9496b211f4cbae23.png)

### ✅ 数据集概览

| 项目 | 说明 |
|------|------|
| 图像总数 | 8600 张（512×512） |
| 火灾图像（正样本） | 5000 张 |
| 非火灾图像（负样本） | 3600 张 |
| 目标检测标注文件数 | 4500 个 `.txt` 文件（仅含“火”类） |
| 类别 | `fire`（class_id = 0） |
| 分辨率 | 512×512 |
| 采集平台 | DJI Mini 2 无人机（40～90m 高度，30～90° 角度） |
| 标注类型 | YOLO 格式目标检测 + 分类标签 |

> 🔍 注意：**只有 4500 张图像有标注框**，说明其余 500 张火灾图或部分非火图为背景/无框图。

---

我们将分两个任务进行建模：

1. 🔴 **目标检测任务**：检测图像中的“火”区域（推荐）
2. 🟡 **图像分类任务**：判断整图是否为“火灾”场景（可选）

本教程以 **目标检测为主**，使用 YOLOv8 训练 `fire` 类检测器。

---

## ✅ 一、环境搭建（从零开始）

### 1. 确认 CUDA 驱动（GPU 加速）

```bash
nvidia-smi
```
查看 CUDA 版本（如 11.8 或 12.1）。若无 GPU 可用 CPU，但训练较慢。

---

### 2. 安装 Anaconda

- 下载地址：[https://www.anaconda.com/products/distribution](https://www.anaconda.com/products/distribution)
- 安装后打开 **Anaconda Prompt**（Windows）或终端（Mac/Linux）

---

### 3. 创建 Python 虚拟环境

```bash
# 创建环境
conda create -n fire-drone python=3.9

# 激活环境
conda activate fire-drone
```

---

### 4. 安装必要依赖

```bash
# 安装 PyTorch（以 CUDA 11.8 为例）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 安装 Ultralytics YOLOv8
pip install ultralytics

# 安装 OpenCV 和其他工具
pip install opencv-python matplotlib pillow tqdm
```

✅ 验证安装：
```python
import torch
print(torch.cuda.is_available())  # 应输出 True（有 GPU 时）
```

---

## ✅ 二、数据集结构（YOLO 格式）

### 文件目录结构

```
datasets/
└── fire_drone/
    ├── images/
    │   ├── train/
    │   └── val/
    ├── labels/
    │   ├── train/
    │   └── val/
    └── data.yaml
```

---

### 1. 数据划分建议（8:2）

- 总标注图像：4500 张（有火）
- 非火图像：3600 张（可用于训练背景）

📌 **建议划分方式**：

| 集合 | 图像来源 | 数量 |
|------|----------|------|
| train | 3600 张火图 + 2880 张非火图 | 6480 张 |
| val   | 900 张火图 + 720 张非火图   | 1620 张 |

> ✅ 所有 4500 张标注图像都应参与训练/验证。

---

### 2. 创建 `data.yaml`

```yaml
# datasets/fire_drone/data.yaml
train: ../datasets/fire_drone/images/train
val: ../datasets/fire_drone/images/val

nc: 1
names: ['fire']
```

---

## ✅ 三、数据预处理脚本（组织数据）

### 📌 `organize_data.py`

```python
# organize_data.py
import os
import shutil
import random
from pathlib import Path

# 路径配置（请根据你的实际路径修改）
image_dir = "your_dataset/images"        # 所有 8600 张图像
label_dir = "your_dataset/labels"        # 4500 个 .txt 标注文件

# 输出路径
dst = "datasets/fire_drone"
img_train = f"{dst}/images/train"
img_val = f"{dst}/images/val"
lbl_train = f"{dst}/labels/train"
lbl_val = f"{dst}/labels/val"

os.makedirs(img_train, exist_ok=True)
os.makedirs(img_val, exist_ok=True)
os.makedirs(lbl_train, exist_ok=True)
os.makedirs(lbl_val, exist_ok=True)

# 获取所有标注图像（有火）
labeled_images = [f.replace('.txt', '.jpg') for f in os.listdir(label_dir) if f.endswith('.txt')]
labeled_images = [f for f in labeled_images if os.path.exists(os.path.join(image_dir, f))]

# 随机划分 8:2
random.seed(42)
random.shuffle(labeled_images)
split_idx = int(0.8 * len(labeled_images))
train_labeled = labeled_images[:split_idx]  # 3600
val_labeled = labeled_images[split_idx:]    # 900

# 获取非火图像（无标注）
all_images = [f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png'))]
non_fire_images = list(set(all_images) - set(labeled_images))
random.shuffle(non_fire_images)
train_non_fire = non_fire_images[:2880]
val_non_fire = non_fire_images[2880:2880+720]

# 合并训练集和验证集图像
train_files = train_labeled + train_non_fire
val_files = val_labeled + val_non_fire

# 复制图像和标签
def copy_with_labels(img_list, img_dst, lbl_dst):
    for img_file in img_list:
        src_img = os.path.join(image_dir, img_file)
        dst_img = os.path.join(img_dst, img_file)
        shutil.copy(src_img, dst_img)

        # 如果是标注图像，复制对应 .txt
        txt_file = img_file.replace('.jpg', '.txt').replace('.png', '.txt')
        src_lbl = os.path.join(label_dir, txt_file)
        if os.path.exists(src_lbl):
            dst_lbl = os.path.join(lbl_dst, txt_file)
            shutil.copy(src_lbl, dst_lbl)
        else:
            # 非火图：创建空标签文件（YOLO 要求存在）
            with open(os.path.join(lbl_dst, txt_file), 'w') as f:
                pass

copy_with_labels(train_files, img_train, lbl_train)
copy_with_labels(val_files, img_val, lbl_val)

print(f"✅ 数据集划分完成！")
print(f"  训练集: {len(train_files)} 张（含 {len(train_labeled)} 个火）")
print(f"  验证集: {len(val_files)} 张（含 {len(val_labeled)} 个火）")
```

> ⚠️ 请将 `your_dataset/` 替换为你的实际路径。

运行：
```bash
python organize_data.py
```

---

## ✅ 四、训练代码（YOLOv8 官方预训练模型）

### 📌 `train.py`

```python
# train.py
from ultralytics import YOLO
import torch

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# 推荐使用 yolov8m 或 yolov8l（小火点检测更强）
model = YOLO('yolov8m.pt')

results = model.train(
    data='datasets/fire_drone/data.yaml',
    epochs=200,
    imgsz=512,                # 与图像分辨率一致
    batch=32,                 # 显存足够可设 32；不足则 16
    name='fire_drone_yolov8m',
    device=device,
    workers=4,
    optimizer='AdamW',
    lr0=0.001,
    weight_decay=0.0005,
    patience=30,
    project='runs/fire',
    amp=True,
    close_mosaic=15,
    # --- 数据增强 ---
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.5,  # 增强火光亮度
    translate=0.2,
    scale=0.5,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.5,
    degrees=10.0,
)
```

---

## ✅ 五、推理代码（检测新图像）

### 📌 `predict.py`

```python
# predict.py
from ultralytics import YOLO

model = YOLO('runs/fire/fire_drone_yolov8m/weights/best.pt')

results = model.predict(
    source='drone_fire.jpg',
    save=True,
    conf=0.3,
    iou=0.45,
    show=False,
    project='runs/predict',
    name='fire_test',
    imgsz=512
)

for result in results:
    boxes = result.boxes
    print(f"检测到 {len(boxes)} 处火点：")
    for box in boxes:
        conf = float(box.conf)
        print(f"  置信度: {conf:.3f}")
```

---

## ✅ 六、评估模型性能

### 📌 `evaluate.py`

```python
# evaluate.py
from ultralytics import YOLO

model = YOLO('runs/fire/fire_drone_yolov8m/weights/best.pt')

metrics = model.val(
    data='datasets/fire_drone/data.yaml',
    split='val',
    imgsz=512,
    batch=32,
    conf=0.001,
    iou=0.6,
    device='cuda' if torch.cuda.is_available() else 'cpu',
    project='runs/eval',
    name='fire_val'
)

print(f"mAP@0.5:  {metrics.box.map:.4f}")
print(f"mAP@0.5:0.95: {metrics.box.map50_95:.4f}")
print(f"Precision: {metrics.box.p:.4f}")
print(f"Recall:    {metrics.box.r:.4f}")
```

---

## ✅ 七、分类任务（可选）

如果你只想做 **图像级分类**（是否起火），可使用 YOLOv8 分类模型：

```python
# 分类训练
model = YOLO('yolov8m-cls.pt')
model.train(data='datasets/fire_cls', epochs=100, imgsz=512)
```

需组织为：
```
datasets/fire_cls/
  ├── train/
  │   ├── fire/
  │   └── no_fire/
  └── val/
      ├── fire/
      └── no_fire/
```

---



---

### 🔔tx同学的温馨提示

- 关注 `Recall`，避免漏检小火点
- 可使用 `imgsz=640` 提升小目标检测（需裁剪或缩放）
- 若部署到边缘设备，可导出为 ONNX


