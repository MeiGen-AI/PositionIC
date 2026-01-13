import torch
import numpy as np
from PIL import Image, ImageDraw
import matplotlib.cm as cm
import torch
def tensor_to_heatmap(tensor, colormap='jet', clip_min=0.0, clip_max=1.0):
    """
    将值在0-1范围内的张量转换为RGB热力图图像
    
    参数:
        tensor (torch.Tensor): 形状为 [1, H, W] 的输入张量
        colormap (str): matplotlib 中的颜色图名称 ('jet', 'coolwarm', 'viridis' 等)
        clip_min (float): 最小裁剪值
        clip_max (float): 最大裁剪值
    
    返回:
        PIL.Image: RGB图像对象
    """
    # 验证输入形状
    if tensor.dim() != 3 or tensor.shape[0] != 1:
        raise ValueError(f"输入张量形状应为 [1, H, W]，但得到的是 {tensor.shape}")
    
    # 确保张量在正确的设备上
    if tensor.device.type != 'cpu':
        tensor = tensor.cpu()
    
    # 移除通道维度并转换为NumPy数组
    heatmap = tensor.squeeze(0).numpy()
    
    # 确保数值范围在0-1之间
    heatmap = np.clip(heatmap, clip_min, clip_max)
    
    # 归一化到0-1范围
    heatmap = (heatmap - clip_min) / (clip_max - clip_min + 1e-8)
    
    # 使用matplotlib的colormap转换为RGBA
    cmap = cm.get_cmap(colormap)
    rgba_image = cmap(heatmap, bytes=False)  # 返回浮点数格式的RGBA
    
    # 转换为0-255范围的RGB图像
    rgb_image = (rgba_image[..., :3] * 255).astype(np.uint8)
    
    return Image.fromarray(rgb_image)

def make_heatmap(x, double_block, sample_block, line_color = 'green', line_width = 5):
    x = torch.log1p(x*1000).float()
    min_val = x.min()
    max_val = x.max()
    x = (x - min_val) / (max_val - min_val + 1e-8)
    x = tensor_to_heatmap(x)

    attn_len = []#[512,4096,1024]
    draw = ImageDraw.Draw(x)
    # 计算网格线坐标（水平和垂直方向）
    positions = []#[0]  # 起点坐标为0
    current = 0
    for s in attn_len:
        current += s
        positions.append(current)
    # 绘制水平网格线
    for y in positions:  # 排除首尾的0和a
        draw.line([(0, y), (x.width, y)], fill=line_color, width=line_width)
    # 绘制垂直网格线
    for x_ in positions:
        draw.line([(x_, 0), (x_, x.height)], fill=line_color, width=line_width)

        
    x.save(f'./saved_pic/attn_map_ref/sample-{sample_block}_doubleblock-{double_block}.png')

# 示例使用
if __name__ == "__main__":
    # 创建测试张量 [1, 512, 512]
    height, width = 512, 512
    
    # 创建一个从左上到右下逐渐变化的张量
    x = torch.linspace(0, 1, width)
    y = torch.linspace(0, 1, height)
    grid_x, grid_y = torch.meshgrid(x, y, indexing='xy')
    
    # 创建对角线渐变 (0.0到1.0)
    tensor = (grid_x + grid_y) / 2
    tensor = tensor.unsqueeze(0)  # 添加批维度 [1, 512, 512]
    
    # 添加一个圆形热点
    center_x, center_y = width // 3, height // 3
    radius = min(width, height) // 4
    
    for i in range(height):
        for j in range(width):
            dist = ((i - center_y) ** 2 + (j - center_x) ** 2) ** 0.5
            if dist < radius:
                tensor[0, i, j] = max(tensor[0, i, j], (radius - dist) / radius)
    
    # 转换为热力图
    heatmap_image = tensor_to_heatmap(tensor, colormap='jet')
    
    # 保存并显示
    heatmap_image.save('heatmap.png')
    heatmap_image.show()