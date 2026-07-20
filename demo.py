import torch
from PIL import Image
import torchvision.transforms as transforms
from models.experimental import attempt_load
from utils.general import scale_boxes
from utils.plots import plot_one_box
from utils.torch_utils import select_device

# 设置设备
device = select_device('cpu')

# 加载模型
model = attempt_load('runs/train/exp8/weights/best.pt', map_location=device)  # 加载模型

# 图像路径
img_path = "./dataset1/images/1.jpg"

# 加载图像
img = Image.open(img_path).convert('RGB')

# 定义预处理转换
transform = transforms.Compose([
    transforms.Resize((640, 640)),  # 调整图像大小
    transforms.ToTensor(),  # 将图像转换为 Tensor
])

# 应用预处理转换
img_tensor = transform(img)

# 添加批次维度
img_tensor = img_tensor.unsqueeze(0).to(device)

# 进行推理
pred = model(img_tensor, augment=False, visualize=False)

# 应用非最大抑制
pred = non_max_suppression(pred, 0.25, 0.45, classes=None, agnostic=False)

# 处理推理结果
for i, det in enumerate(pred):  # 检测每一张图像
    if len(det):
        # 将坐标映射回原始图像
        det[:, :4] = scale_coords(img_tensor.shape[2:], det[:, :4], img.shape).round()

        # 绘制检测框
        for *xyxy, conf, cls in reversed(det):
            label = f'{model.names[int(cls)]} {conf:.2f}'
            plot_one_box(xyxy, img, label=label, color=(255, 0, 0), line_thickness=3)

# 显示结果
img.show()