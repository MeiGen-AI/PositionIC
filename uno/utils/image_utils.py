from PIL import Image, ImageDraw
import random
import torch
import torchvision.transforms.functional as TVF
from torchvision.transforms import InterpolationMode
from torchvision import transforms

import torch
from collections import defaultdict

def analyze_mask_overlap_gpu(masks: torch.Tensor, device=None):
    """
    分析mask的重叠关系与前景数量（GPU并行版本）

    参数:
        masks: [B, N, H, W] 的 0/1 mask 张量
        device: 指定设备，如 "cuda" 或 "cpu"；若为None自动检测
    
    返回:
        overlap_info_list: 每个batch的 {mask组合tuple: [patch_idx_list]}
        fg_count_list: 每个batch的每个mask前景像素数量
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    masks = masks.to(device)
    B, N, H, W = masks.shape
    HW = H * W

    masks_flat = (masks > 0.5).reshape(B, N, HW).int()  # [B, N, HW]
    overlap_info_list = []
    fg_count_list = []

    for b in range(B):
        batch_masks = masks_flat[b]  # [N, HW]
        # 每个 mask 的前景像素数量
        fg_counts = batch_masks.sum(dim=1).cpu().tolist()

        # 计算每个patch有多少mask激活
        active_counts = batch_masks.sum(dim=0)  # [HW]

        # 找出至少有两个mask激活的像素
        overlap_idx = torch.nonzero(active_counts >= 2, as_tuple=False).squeeze(1)
        overlap_dict = defaultdict(list)

        if overlap_idx.numel() > 0:
            # 提取这些位置对应的mask激活情况
            overlap_mask_slice = batch_masks[:, overlap_idx]  # [N, num_overlap]

            # 将每列的激活mask组合编码成字符串或tuple
            # 为避免 Python 循环，这里用 GPU->CPU 向量化+batch处理
            overlap_mask_slice = overlap_mask_slice.t().cpu().numpy()  # [num_overlap, N]
            for col_idx, active in enumerate(overlap_mask_slice):
                active_mask_ids = tuple(i for i, v in enumerate(active) if v)
                if len(active_mask_ids) >= 2:
                    overlap_dict[active_mask_ids].append(int(overlap_idx[col_idx]))

        overlap_info_list.append(dict(overlap_dict))
        fg_count_list.append(fg_counts)

    return overlap_info_list, fg_count_list



def concat_images(image_files, width, height):
    COL = len(image_files) #指定拼接图片的列数
    ROW = 1 #指定拼接图片的行数
    UNIT_HEIGHT_SIZE = height #图片高度
    UNIT_WIDTH_SIZE = width #图片宽度
    target = Image.new('RGB', (UNIT_WIDTH_SIZE * COL, UNIT_HEIGHT_SIZE * ROW)) #创建成品图的画布
    #第一个参数RGB表示创建RGB彩色图，第二个参数传入元组指定图片大小，第三个参数可指定颜色，默认为黑色
    for row in range(ROW):
        for col in range(COL):
            #对图片进行逐行拼接
            #paste方法第一个参数指定需要拼接的图片，第二个参数为二元元组（指定复制位置的左上角坐标）
            #或四元元组（指定复制位置的左上角和右下角坐标）
            target.paste(image_files[COL*row+col], (0 + UNIT_WIDTH_SIZE*col, 0 + UNIT_HEIGHT_SIZE*row))
    return target


# 假设pil_image是已加载的Image对象，bbox=[x1,y1,x2,y2]
def draw_rectangle(pil_image, bbox, color = "red"):
    # 创建绘图对象
    draw = ImageDraw.Draw(pil_image)
    
    x1 = min(bbox[0],bbox[2])
    y1 = min(bbox[1],bbox[3])
    x2 = max(bbox[0],bbox[2])
    y2 = max(bbox[1],bbox[3])
    # 转换坐标格式（支持列表或元组）
    rectangle_coords = [(x1,y1), (x2,y2)]
    
    # 绘制矩形（红色边框，线宽3像素）
    draw.rectangle(rectangle_coords, outline=color, width=3)
    
    return pil_image


def random_bbox(width, height, min_weight=16):
    w_len = width // 32
    h_len = height // 32
    x1 = random.randint(0, 32 - min_weight)    
    y1 = random.randint(0, 32 - min_weight)   
    # 计算右下角坐标 (x2, y2)，确保不越界
    rect_width = random.randint(min_weight, 32 - x1)
    rect_height = random.randint(min_weight, 32 - y1)
    x2 = x1 + rect_width
    y2 = y1 + rect_height
    bbox = [x1 * w_len, y1 * h_len, x2 * w_len, y2 * h_len]
    bbox = [min(max(0,x),width) if i%2==0 else min(max(0,x),height) for i,x in enumerate(bbox)]
    return [bbox]


def bbox_to_mask(bbox, img_h, img_w, resize = False):
    assert img_h % 16 == 0 and img_w % 16 == 0, "img_h and img_w must be a multiple of 16!"
    mask = torch.zeros((img_h, img_w), dtype=torch.float32)
    #size = (32,32) if img_h == 512 else (64,64)
    size = (img_h // 16, img_w // 16)
    if max(bbox)<=1.0:    #百分比的bbox
        bbox = [bbox[0]*img_w, bbox[1]*img_h, bbox[2]*img_w, bbox[3]*img_h]
    x1, y1, x2, y2 = map(int, bbox)
    mask[y1:y2, x1:x2] = 1.0  # 切片赋值
    mask = TVF.resize(mask.unsqueeze(0), size, interpolation = InterpolationMode.NEAREST)[0]
    return mask


class FourierEmbedder():
    def __init__(self, num_freqs=64, temperature=10000):
        self.num_freqs = num_freqs
        self.temperature = temperature
        self.freq_bands = temperature ** ( torch.arange(num_freqs) / num_freqs )  # [c]  c = num_freqs

    @torch.no_grad()
    def __call__(self, x, cat_dim=-1):  # num_freqs*2*4
        "x: arbitrary shape of tensor. dim: cat dim"
        out = []
        for freq in self.freq_bands:
            out.append( torch.sin( freq*x ) )
            out.append( torch.cos( freq*x ) )
        return torch.cat(out, cat_dim)
    

def bbox_round(x, min_num, max_num):
    return min(max(int(x),min_num),max_num)

#以指定bbox为中心裁剪图像，并保持目标尺寸为w×h（不足部分补0），同时调整bbox到新图像坐标系
def center_crop_with_bbox(image, bbox, target_w_, target_h_):
    # 解析bbox坐标 [x1, y1, x2, y2]
    if bbox is None:
        bbox = image.getbbox()
    x1, y1, x2, y2 = bbox
    target_w = target_h = max(x2-x1,y2-y1)
    # 计算bbox中心点坐标[4](@ref)
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    
    # 计算目标裁剪区域的左上角坐标[3,10](@ref)
    left = max(0, int(cx - target_w/2))
    top = max(0, int(cy - target_h/2))
    right = min(image.width, int(cx + target_w/2))
    bottom = min(image.height, int(cy + target_h/2))
    
    # 执行裁剪[10](@ref)
    cropped = image.crop((left, top, right, bottom))

    # 创建目标尺寸的黑色背景画布[5](@ref)
    result = Image.new('RGB', (target_w, target_h), (0, 0, 0))
    
    # 计算粘贴位置（居中）[3](@ref)
    paste_x = (target_w - cropped.width) // 2
    paste_y = (target_h - cropped.height) // 2
    
    # 将裁剪区域粘贴到画布上[10](@ref)
    result.paste(cropped, (paste_x, paste_y))

        # 计算坐标偏移量[4](@ref)
    offset_x = left - paste_x
    offset_y = top - paste_y
    
    # 调整bbox到新图像坐标系[4](@ref)
    new_bbox = [
        bbox_round((x1 - offset_x) * target_w_/target_w,0,511),
        bbox_round((y1 - offset_y) * target_h_/target_h,0,511),
        bbox_round((x2 - offset_x) * target_w_/target_w,0,511),
        bbox_round((y2 - offset_y) * target_h_/target_h,0,511),
    ]
    result = result.resize((target_w_, target_h_))
    return result, new_bbox


class RandomCropResizeWithProb:
    """
    以一定概率随机裁剪+缩放，否则直接返回原图。

    Args:
        crop_size (tuple): 随机裁剪的目标尺寸 (h, w)
        resize_size (tuple): 输出缩放尺寸 (h, w)
        prob (float): 执行随机裁剪的概率 [0,1]
        interpolation (int): 插值方式，默认 BICUBIC
    """
    def __init__(self, crop_size=(384, 384), resize_size=(512, 512), prob=0.5, interpolation=Image.BICUBIC):
        self.crop_size = crop_size
        self.resize_size = resize_size
        self.prob = prob
        self.interpolation = interpolation

        self.random_crop = transforms.RandomCrop(crop_size)
        self.resize = transforms.Resize(resize_size, interpolation=interpolation)

    def __call__(self, img: Image.Image):
        """
        对输入图像执行随机裁剪 + 缩放操作。
        输入与输出均为 PIL.Image。
        """
        if not isinstance(img, Image.Image):
            raise TypeError(f"Input must be a PIL.Image, got {type(img)}")

        # 以prob的概率执行随机裁剪
        if random.random() < self.prob:
            img = self.random_crop(img)

        # 最后统一resize
        img = self.resize(img)
        return img