import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
import torchvision.transforms.functional as F_tv
import os
import cv2 # 使用 OpenCV 加载图像，兼容性更好

# --- 模型定义 (Simple U-Net) ---

# 辅助函数：卷积块
def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        nn.ReLU(inplace=True)
    )

# 辅助函数：编码器块 (下采样)
def encoder_block(in_channels, out_channels):
    block = conv_block(in_channels, out_channels)
    pool = nn.MaxPool2d(kernel_size=2, stride=2)
    return block, pool

# 辅助函数：解码器块 (上采样)
def decoder_block(in_channels, out_channels):
    # ConvTranspose2d 进行上采样
    upconv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
    # convs 接收的是上采样结果和 skip connection 的拼接
    convs = conv_block(in_channels, out_channels) # 注意这里的in_channels是拼接后的通道数
    return upconv, convs

class SimpleUNet(nn.Module):
    """
    一个简化的 U-Net 模型用于图像二值化。
    输入是 RGB 或灰度图像 (3 或 1 通道)，输出是前景概率图 (1 通道)。
    """
    def __init__(self, in_channels=3, out_channels=1):
        super(SimpleUNet, self).__init__()

        # 编码器 (下采样路径)
        self.enc1_conv, self.enc1_pool = encoder_block(in_channels, 64)
        self.enc2_conv, self.enc2_pool = encoder_block(64, 128)
        self.enc3_conv, self.enc3_pool = encoder_block(128, 256)
        self.enc4_conv, self.enc4_pool = encoder_block(256, 512)

        # 瓶颈层
        self.bottleneck_conv = conv_block(512, 1024)

        # 解码器 (上采样路径)
        # 注意：上采样后的通道数 + skip connection 的通道数 = convs 的输入通道数
        self.dec4_upconv, self.dec4_convs = decoder_block(1024, 512) # upconv output 512, skip 512 -> convs input 1024
        self.dec3_upconv, self.dec3_convs = decoder_block(512, 256)  # upconv output 256, skip 256 -> convs input 512
        self.dec2_upconv, self.dec2_convs = decoder_block(256, 128)  # upconv output 128, skip 128 -> convs input 256
        self.dec1_upconv, self.dec1_convs = decoder_block(128, 64)   # upconv output 64, skip 64 -> convs input 128

        # 输出层
        # 输出通道为1，值代表像素为前景(文字)的 logit (未经过 sigmoid)
        self.output_conv = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        # 编码器
        enc1 = self.enc1_conv(x)
        enc1_pooled = self.enc1_pool(enc1)

        enc2 = self.enc2_conv(enc1_pooled)
        enc2_pooled = self.enc2_pool(enc2)

        enc3 = self.enc3_conv(enc2_pooled)
        enc3_pooled = self.enc3_pool(enc3)

        enc4 = self.enc4_conv(enc3_pooled)
        enc4_pooled = self.enc4_pool(enc4)

        # 瓶颈层
        bottleneck = self.bottleneck_conv(enc4_pooled)

        # 解码器 (带跳跃连接)
        dec4_upsampled = self.dec4_upconv(bottleneck)
        # 确保上采样后的尺寸与对应的编码器特征图尺寸匹配
        # F.interpolate 提供了更灵活的尺寸控制
        dec4_upsampled = F.interpolate(dec4_upsampled, size=enc4.size()[2:], mode='bilinear', align_corners=True)
        dec4 = torch.cat([dec4_upsampled, enc4], dim=1) # 沿通道维度拼接
        dec4 = self.dec4_convs(dec4)

        dec3_upsampled = self.dec3_upconv(dec4)
        dec3_upsampled = F.interpolate(dec3_upsampled, size=enc3.size()[2:], mode='bilinear', align_corners=True)
        dec3 = torch.cat([dec3_upsampled, enc3], dim=1)
        dec3 = self.dec3_convs(dec3)

        dec2_upsampled = self.dec2_upconv(dec3)
        dec2_upsampled = F.interpolate(dec2_upsampled, size=enc2.size()[2:], mode='bilinear', align_corners=True)
        dec2 = torch.cat([dec2_upsampled, enc2], dim=1)
        dec2 = self.dec2_convs(dec2)

        dec1_upsampled = self.dec1_upconv(dec2)
        dec1_upsampled = F.interpolate(dec1_upsampled, size=enc1.size()[2:], mode='bilinear', align_corners=True)
        dec1 = torch.cat([dec1_upsampled, enc1], dim=1)
        dec1 = self.dec1_convs(dec1)

        # 输出层 (返回 logit，不在这里加 sigmoid，通常在损失函数中处理)
        output = self.output_conv(dec1)
        return output # 返回 logit

# --- 工具函数 ---

def preprocess_image(image, target_size=(256, 256)):
    """
    加载并预处理图像，转换为 PyTorch Tensor。
    Args:
        image (str or PIL.Image or np.ndarray): 输入图像路径或图像对象。
        target_size (tuple): 模型期望的输入尺寸 (H, W)。
    Returns:
        tuple: (image_tensor, original_size)
    """
    if isinstance(image, str):
        # 如果输入是路径，使用 cv2 读取
        img = cv2.imread(image, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Image not found at {image}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # cv2 默认 BGR，转为 RGB
        img_pil = Image.fromarray(img)
    elif isinstance(image, (Image.Image, np.ndarray)):
        # 如果输入已经是 PIL Image 或 numpy array
        if isinstance(image, np.ndarray):
             if len(image.shape) == 2: # 灰度 numpy 数组
                 img_pil = Image.fromarray(image, mode='L').convert('RGB') # 转为 RGB 方便处理
             elif len(image.shape) == 3: # 彩色 numpy 数组
                 img_pil = Image.fromarray(image)
             else:
                  raise ValueError(f"Unsupported numpy array shape: {image.shape}")
        else: # PIL Image
             if image.mode != 'RGB':
                 img_pil = image.convert('RGB')
             else:
                 img_pil = image

    original_size = img_pil.size # (Width, Height)

    # 调整大小 (保持比例或直接缩放取决于具体需求，这里简单直接缩放)
    # 实际应用中，为了保持宽高比且不丢失信息，更复杂的 padding/cropping 策略更好
    # 注意：PIL resize 参数是 (Width, Height)
    img_resized = img_pil.resize((target_size[1], target_size[0]), Image.BILINEAR)

    # 转换为 Tensor 并归一化到 [0, 1]
    img_tensor = F_tv.to_tensor(img_resized) # 转为 Tensor, 范围自动变为 [0, 1]

    # 添加 Batch 维度
    img_tensor = img_tensor.unsqueeze(0) # Shape: (1, C, H, W)

    return img_tensor, original_size


def postprocess_output(output_tensor, original_size, threshold=0.0): # 修改默认阈值
    """
    将模型输出的概率图后处理为二值图像 (白底黑字)。
    Args:
        output_tensor (torch.Tensor): 模型输出的 logit tensor (Shape: 1, 1, H, W)。
        original_size (tuple): 原始图像尺寸 (Width, Height)。
        threshold (float): 阈值，大于此值的 logit 对应的像素被认为是前景。
                           注意这里是 logit 的阈值，不是 sigmoid 后的概率阈值。
                           如果模型输出层加了 sigmoid，这里需要调整阈值和应用 sigmoid。
                           当前 SimpleUNet 输出是 logit，所以阈值通常设为 0.0 (对应 sigmoid 0.5)。
    Returns:
        PIL.Image: 白底黑字的二值图像。
    """
    # 应用 Sigmoid 获取概率
    prob_map = torch.sigmoid(output_tensor)

    # 去除 Batch 维度和通道维度
    prob_map = prob_map.squeeze(0).squeeze(0) # Shape: (1, 1, H, W) -> (H, W)

    # 阈值化：概率 > threshold 的像素认为是前景 (文字)
    # 注意：如果模型输出的是 logit，阈值通常设为 0.0 (对应概率 0.5)。
    # 如果模型输出的是概率 (加了 sigmoid)，阈值通常设为 0.5。
    # 当前模型输出是 logit，所以比较 logit 和 threshold (默认 0.0) 等价于比较 sigmoid(logit) 和 sigmoid(threshold=0.0) = 0.5
    binary_mask = (output_tensor.squeeze(0).squeeze(0) > threshold) # 直接用 logit 比较阈值

    # 转换为 uint8 numpy array (0 或 1)
    # True -> 1 (文字), False -> 0 (背景)
    binary_mask_np = binary_mask.byte().cpu().numpy()

    # 转换为白底黑字图像
    # 我们想要 白底 (255) 黑字 (0)
    # 当前 binary_mask_np: 1 代表文字，0 代表背景
    # 需要映射 1 -> 0, 0 -> 255
    result_img_np = np.where(binary_mask_np == 1, 0, 255).astype(np.uint8) # 文字变0 (黑色), 背景变255 (白色)

    # 转换为 PIL Image (灰度模式 'L')
    result_img_pil = Image.fromarray(result_img_np, mode='L')

    # 恢复到原始图像尺寸
    # 注意：二值图像 resize 用 NEAREST 保持边缘清晰
    result_img_pil_resized = result_img_pil.resize(original_size, Image.NEAREST)

    return result_img_pil_resized

# --- 主二值化函数 ---

def binarize_document(input_source, output_image_path, model=None, model_path=None, target_size=(256, 256)):
    """
    使用模型对古籍文档图像进行二值化。

    Args:
        input_source (str or PIL.Image or np.ndarray): 输入古籍图像的文件路径或图像对象。
        output_image_path (str): 保存二值化结果的文件路径。
        model (torch.nn.Module, optional): 已经加载并设置好权重的模型实例。如果提供，则忽略 model_path。
        model_path (str, optional): 预训练模型权重文件 (.pth) 的路径。如果 model 为 None，则尝试加载此路径下的模型。
        target_size (tuple): 模型训练时使用的输入图像尺寸 (H, W)。推理时图片会被 resize 到此尺寸。
    """
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 初始化或加载模型
    if model is None:
        # 假设模型输入是 RGB (3通道)，输出是前景 logit (1通道)
        model = SimpleUNet(in_channels=3, out_channels=1)
        if model_path and os.path.exists(model_path):
            try:
                # 加载模型权重，map_location 确保在不同设备上都能加载
                model.load_state_dict(torch.load(model_path, map_location=device))
                print(f"成功加载模型权重自 {model_path}")
            except Exception as e:
                print(f"加载模型权重时发生错误: {e}")
                print("请确保模型定义 (SimpleUNet) 与保存权重的模型结构一致。")
                print("将使用随机初始化权重进行推理。")
                # 不 return，继续使用随机权重的模型
        else:
            print(f"未指定模型路径或未找到模型文件 {model_path}。将使用随机初始化权重进行推理。")
            # 不 return，继续使用随机权重的模型
    else:
         print("使用提供的模型实例进行推理。")


    # 将模型移动到指定设备并设置为评估模式
    model.to(device)
    model.eval()

    # 加载并预处理输入图像
    try:
        input_tensor, original_size = preprocess_image(input_source, target_size=target_size)
        input_tensor = input_tensor.to(device)
        print(f"加载并预处理图像完成。")
        print(f"原始尺寸: {original_size}, 处理后输入模型尺寸: {input_tensor.shape}")
    except FileNotFoundError as e:
        print(e)
        return
    except Exception as e:
        print(f"预处理图像时发生错误: {e}")
        return

    # 进行推理
    with torch.no_grad(): # 在推理阶段不计算梯度，节省资源
        output_logit_map = model(input_tensor)

    # 后处理输出 logit 图
    try:
        # 使用默认阈值 0.0 (对应 sigmoid 0.5)
        binarized_image = postprocess_output(output_logit_map, original_size=original_size, threshold=0.0)
        print("后处理完成，生成二值图像。")
    except Exception as e:
        print(f"后处理输出时发生错误: {e}")
        return

    # 保存结果图像
    try:
        # 确保输出目录存在
        output_dir = os.path.dirname(output_image_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"创建输出目录: {output_dir}")

        binarized_image.save(output_image_path)
        print(f"二值化结果已保存至 {output_image_path}")
    except Exception as e:
        print(f"保存结果图像时发生错误: {e}")

# --- 生成一个简单的合成图像作为演示输入 ---
def create_dummy_image(width=500, height=400):
    """创建一个简单的合成图像，模拟文档内容"""
    img_np = np.full((height, width, 3), 240, dtype=np.uint8) # 淡灰色背景

    # 添加一些黑色矩形模拟文字
    cv2.rectangle(img_np, (50, 50), (450, 80), (0, 0, 0), -1)
    cv2.rectangle(img_np, (50, 100), (400, 130), (0, 0, 0), -1)
    cv2.rectangle(img_np, (50, 150), (350, 180), (0, 0, 0), -1)
    cv2.rectangle(img_np, (50, 200), (420, 230), (0, 0, 0), -1)

    # 添加一些圆点模拟噪声或墨迹
    for _ in range(50):
        cx, cy = np.random.randint(0, width), np.random.randint(0, height)
        radius = np.random.randint(1, 4)
        cv2.circle(img_np, (cx, cy), radius, (0, 0, 0), -1)

    # 添加一些曲线模拟手写痕迹
    pts = np.random.randint(50, 350, (10, 2), np.int32)
    pts = pts.reshape((-1, 1, 2))
    cv2.polylines(img_np, [pts], False, (0, 0, 0), 2)


    img_pil = Image.fromarray(img_np, mode='RGB')
    print("生成合成演示图像。")
    return img_pil


# --- 主执行块 ---
if __name__ == "__main__":
    print("--- 开始执行深度学习二值化程序 ---")

    # --- 配置 ---
    # ****** 重要说明 ******
    # 1. 如果您有实际的古籍图像文件，请将 input_source_path 替换为您的文件路径。
    #    例如: input_source_path = 'path/to/your/ancient_document.jpg'
    #    如果您想使用合成图像演示流程，保持 input_source_path 为 None。
    # 2. 如果您有训练好的模型权重文件 (.pth)，请将 model_weights_file 替换为您的文件路径。
    #    例如: model_weights_file = 'path/to/your/trained_model.pth'
    #    如果未找到此文件或 model_weights_file 为 None，程序将使用随机初始化的模型，
    #    此时的二值化结果是无意义的随机噪声。
    # **********************

    input_source_path = None # 设置为 None 使用合成演示图像
    # input_source_path = '请在这里填写您的实际输入图像文件路径.jpg'

    output_image_path = 'binarized_output.png' # 二值化结果保存路径

    model_weights_file = None # 设置为 None 使用随机权重模型
    # model_weights_file = '请在这里填写您的实际模型权重文件路径.pth'

    # 模型训练时使用的输入图像尺寸，推理时输入会 resize 到这个尺寸
    # 如果您训练时使用了其他尺寸，请修改这里
    model_input_size = (256, 256) # Height, Width

    # 是否使用合成图像进行演示
    use_dummy_image = input_source_path is None

    # --- 准备输入图像 ---
    if use_dummy_image:
        # 生成合成图像作为输入
        input_image_source = create_dummy_image(width=600, height=500) # 生成一个 600x500 的图像
        print(f"使用合成图像进行演示。")
    else:
        # 使用实际文件路径作为输入
        input_image_source = input_source_path
        print(f"使用文件图像进行处理: {input_source_path if input_source_path else '未指定文件路径'}")
        if not os.path.exists(input_image_source):
            print(f"错误：输入的图像文件不存在: {input_image_source}")
            exit() # 文件不存在则退出

    # --- 执行二值化 ---
    # 如果 model_weights_file 是 None 或文件不存在，binarize_document 函数内部会打印提示并使用随机权重
    binarize_document(
        input_source=input_image_source,
        output_image_path=output_image_path,
        model_path=model_weights_file,
        target_size=model_input_size
    )

    print("\n--- 脚本执行完毕 ---")
    print(f"二值化结果已保存至 {output_image_path}")
    if model_weights_file is None or not (model_weights_file and os.path.exists(model_weights_file)):
         print("\n注意：由于未使用训练好的模型权重，输出结果是无意义的随机噪声。")
         print("请准备您的训练数据，训练模型，然后将 model_weights_file 指向训练得到的 .pth 文件，再次运行此脚本。")
