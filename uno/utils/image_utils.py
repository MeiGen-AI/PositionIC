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
    Analyze the overlap relationship and foreground quantity of masks
    Parameters:
    Masks: 0/1 mask tensor for [B, N, H, W]
    Device: Specify the device, such as "CUDA" or "CPU"; If it is None, it will be automatically detected
        
    Return:
    Overlap_info_st: {mask combination tuple: [patch_idx_st]} for each batch
    Fg_comnt_st: The number of foreground pixels per mask for each batch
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
        fg_counts = batch_masks.sum(dim=1).cpu().tolist()

        active_counts = batch_masks.sum(dim=0)  # [HW]

        overlap_idx = torch.nonzero(active_counts >= 2, as_tuple=False).squeeze(1)
        overlap_dict = defaultdict(list)

        if overlap_idx.numel() > 0:
            overlap_mask_slice = batch_masks[:, overlap_idx]  # [N, num_overlap]

            overlap_mask_slice = overlap_mask_slice.t().cpu().numpy()  # [num_overlap, N]
            for col_idx, active in enumerate(overlap_mask_slice):
                active_mask_ids = tuple(i for i, v in enumerate(active) if v)
                if len(active_mask_ids) >= 2:
                    overlap_dict[active_mask_ids].append(int(overlap_idx[col_idx]))

        overlap_info_list.append(dict(overlap_dict))
        fg_count_list.append(fg_counts)

    return overlap_info_list, fg_count_list



def concat_images(image_files, width, height):
    COL = len(image_files) 
    ROW = 1 
    UNIT_HEIGHT_SIZE = height
    UNIT_WIDTH_SIZE = width 
    target = Image.new('RGB', (UNIT_WIDTH_SIZE * COL, UNIT_HEIGHT_SIZE * ROW)) 
    for row in range(ROW):
        for col in range(COL):
            target.paste(image_files[COL*row+col], (0 + UNIT_WIDTH_SIZE*col, 0 + UNIT_HEIGHT_SIZE*row))
    return target


def draw_rectangle(pil_image, bbox, color = "red"):
    draw = ImageDraw.Draw(pil_image)
    
    x1 = min(bbox[0],bbox[2])
    y1 = min(bbox[1],bbox[3])
    x2 = max(bbox[0],bbox[2])
    y2 = max(bbox[1],bbox[3])
    rectangle_coords = [(x1,y1), (x2,y2)]
    
    draw.rectangle(rectangle_coords, outline=color, width=3)
    
    return pil_image


def random_bbox(width, height, min_weight=16):
    w_len = width // 32
    h_len = height // 32
    x1 = random.randint(0, 32 - min_weight)    
    y1 = random.randint(0, 32 - min_weight)   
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
    size = (img_h // 16, img_w // 16)
    if max(bbox)<=1.0:    
        bbox = [bbox[0]*img_w, bbox[1]*img_h, bbox[2]*img_w, bbox[3]*img_h]
    x1, y1, x2, y2 = map(int, bbox)
    mask[y1:y2, x1:x2] = 1.0  
    mask = TVF.resize(mask.unsqueeze(0), size, interpolation = InterpolationMode.NEAREST)[0]
    return mask


def bbox_round(x, min_num, max_num):
    return min(max(int(x),min_num),max_num)

def center_crop_with_bbox(image, bbox, target_w_, target_h_):
    if bbox is None:
        bbox = image.getbbox()
    x1, y1, x2, y2 = bbox
    target_w = target_h = max(x2-x1,y2-y1)
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    
    left = max(0, int(cx - target_w/2))
    top = max(0, int(cy - target_h/2))
    right = min(image.width, int(cx + target_w/2))
    bottom = min(image.height, int(cy + target_h/2))
    
    cropped = image.crop((left, top, right, bottom))

    result = Image.new('RGB', (target_w, target_h), (0, 0, 0))
    
    paste_x = (target_w - cropped.width) // 2
    paste_y = (target_h - cropped.height) // 2
    
    result.paste(cropped, (paste_x, paste_y))

    offset_x = left - paste_x
    offset_y = top - paste_y
    
    new_bbox = [
        bbox_round((x1 - offset_x) * target_w_/target_w,0,511),
        bbox_round((y1 - offset_y) * target_h_/target_h,0,511),
        bbox_round((x2 - offset_x) * target_w_/target_w,0,511),
        bbox_round((y2 - offset_y) * target_h_/target_h,0,511),
    ]
    result = result.resize((target_w_, target_h_))
    return result, new_bbox


class RandomCropResizeWithProb:
    def __init__(self, crop_size=(384, 384), resize_size=(512, 512), prob=0.5, interpolation=Image.BICUBIC):
        self.crop_size = crop_size
        self.resize_size = resize_size
        self.prob = prob
        self.interpolation = interpolation

        self.random_crop = transforms.RandomCrop(crop_size)
        self.resize = transforms.Resize(resize_size, interpolation=interpolation)

    def __call__(self, img: Image.Image):
        if not isinstance(img, Image.Image):
            raise TypeError(f"Input must be a PIL.Image, got {type(img)}")

        if random.random() < self.prob:
            img = self.random_crop(img)

        img = self.resize(img)
        return img