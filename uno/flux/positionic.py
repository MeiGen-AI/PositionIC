import torch
from torch import Tensor, nn
from einops import rearrange, repeat
from itertools import combinations

from typing import List

def generate_exponential_sum_one_sequence_native(n: int, a: float) -> List[float]:
    a*=10
    if n == 1:
        return [1.0]
    base = 1.0 + a
    
    if a == 0:
        denominator = float(n)
        sequence = [1.0 / denominator] * n
        return sequence
    
    denominator = (base**n - 1.0) / a 
    
    if denominator == 0:
        return [0.0] * n 
        
    sequence = [
        (base**(k - 1)) / denominator
        for k in range(1, n + 1)
    ]
    
    return sequence


class get_attn_mask(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.txt_match_ref = True 
        self.use_attn_mask = True

    def save_img(self, attn_mask, attn_len, line_color = 'red', line_width = 7):
        from PIL import Image, ImageDraw
        import numpy as np
        if attn_mask.dim() == 3:
            for i in range(attn_mask.shape[0]):
                img_np = (attn_mask[i]*255).cpu().squeeze().numpy().astype(np.uint8) 
                img = Image.fromarray(img_np, mode="L").convert('RGB')  
                draw = ImageDraw.Draw(img)
                positions = [0]  
                current = 0
                for s in attn_len:
                    current += s
                    positions.append(current)
                for y in positions:  
                    draw.line([(0, y), (img.width, y)], fill=line_color, width=line_width)
                for x in positions:
                    draw.line([(x, 0), (x, img.height)], fill=line_color, width=line_width)
                img.save(f"saved_pic/binary_{i}.png")

    def forward(
        self,
        txt_ids: Tensor,
        img_ids: Tensor,
        img: Tensor,
        txt: Tensor,
        params,

        img_in_, #function

        ref_img_ids: Tensor | None = None,
        ref_img: Tensor | None = None,

        fg_txt = None,  # unused

        target_mask = None,  
        overlap = None,
        overlap_config = None,
        density_embedding = None,
    ):
        target_mask = rearrange(target_mask, "b c h w -> b c (h w) ") 
        B, N, D = target_mask.shape
        if target_mask.min() < 0:
            target_mask = (target_mask + 1.)/2.

        overlap_info = overlap['overlap_info']
        fg_count = overlap['fg_count']
        if overlap_config['use_nerf']:
            for batch_index, overlap_one_batch in enumerate(overlap_info):
                for fg_indexes in overlap_one_batch.keys():
                    overlap_paches = overlap_one_batch[fg_indexes]
                    overlap_pach_num = len(overlap_paches)
                    ovarlap_ref_num = len(fg_indexes)

                    if density_embedding is None:
                        overlap_embedding = torch.ones(target_mask.shape[-1],dtype=target_mask.dtype, device=target_mask.device)
                    else:
                        overlap_embedding = density_embedding[batch_index]

                    alpha_list = generate_exponential_sum_one_sequence_native(ovarlap_ref_num, int(overlap_config['a']))
                    alpha_list = torch.tensor(alpha_list, dtype=target_mask.dtype, device=target_mask.device)
                    T = []
                    for i in range(ovarlap_ref_num):    #down to top
                        temp = overlap_embedding
                        for j in range(i):
                            temp = temp - target_mask[batch_index][fg_indexes[j]] * alpha_list[j]
                        temp = torch.exp(temp)
                        T.append(temp)
                    
                    R = []

                    max_R = 1
                    for i in range(ovarlap_ref_num-1, -1, -1):     #top to down
                        if i == ovarlap_ref_num-1:
                            R_i = T[i] * (1-torch.exp(-alpha_list[i])) * target_mask[batch_index][fg_indexes[i]]
                            max_R = R_i
                        else:
                            R_i = T[i] * (1-torch.exp(-alpha_list[i])) * R[-1] * target_mask[batch_index][fg_indexes[i]]
                        R.append(R_i)
                    

                    R.reverse() # top->down  =>  down->top
                    R_i = torch.zeros_like(R[0])
                    R = torch.stack(R)
                    R_sum = R.sum(dim=0)
                    for i in range(ovarlap_ref_num):
                        R_i = R[i]
                        target_mask[batch_index][fg_indexes[i]][overlap_paches] = (R_i / (R_sum + 1e-9))[overlap_paches]
        ###
        backup_img_ids = img_ids
        b, img_len, _ = img.shape

        assert target_mask is not None
        if fg_txt is None: #unused
            fg_txt = []

        
        #generate mask

        ref_num = len(ref_img)
        fg_txt_num = len(fg_txt) 
        img_len = img.shape[1]
        img_len_list = [img_len] + [x.shape[1] for x in ref_img]   #noise + ref1 + ref2 ...
        txt_len = txt.shape[1]
        txt_len_list = [txt_len] + [x.shape[1] for x in fg_txt]    #txt + fg_txt1 + fg_txt2
        ref_start = txt_len * (fg_txt_num + 1) + img_len # ref_img1 start point


        txt_ids = torch.cat([txt_ids] * (len(fg_txt) + 1), dim=1) # len(fg_txt) = 0
        ids = torch.cat((txt_ids, img_ids), dim=1)    
        txt = torch.cat([txt] + fg_txt, dim=1) 
        img_end = img.shape[1]
        if ref_img is not None:
            if isinstance(ref_img, tuple) or isinstance(ref_img, list): 
                img_in = [img] 
                for index, ref in enumerate(ref_img):
                    img_in += [img_in_(ref)]
                img_ids = [ids] 
                for ref_index, ref_ids in enumerate(ref_img_ids):
                    img_ids += [ref_ids]  
                
                img = torch.cat(img_in, dim=1)  
                ids = torch.cat(img_ids, dim=1)

        attn_len = [txt_len] * (fg_txt_num+1) + img_len_list
        mask_len = int(sum(attn_len))
        
        attn_mask = torch.zeros((b, mask_len, mask_len), dtype = torch.float32, device = img.device)    # [b, len, len]
        attn_mask[:, :ref_start, :txt_len] = 1    #x=0 and y=0
        attn_mask[:, :txt_len, :ref_start] = 1

        #diagonal = 1
        start = txt_len
        for i in range(1, len(attn_len)):
            attn_mask[:, start:start + attn_len[i], start:start + attn_len[i]] = 1 
            start += attn_len[i]


        start_h = txt_len
        start_w = ref_start
        for i in range(1, len(txt_len_list)):
            attn_mask[:, start_h:start_h + txt_len_list[i], start_w:start_w + img_len_list[i]] = 1 
            attn_mask[:, start_w:start_w + img_len_list[i], start_h:start_h + txt_len_list[i]] = 1 
            start_h += txt_len_list[i]
            start_w += img_len_list[i]

        # mask between ref_img and target_object
        # ref_img -> bbox
        start_h = ref_start  
        start_w = txt_len * (fg_txt_num+1)
        start_h_fg_txt = txt_len
        for i in range(target_mask.shape[1]):
            ref_len = img_len_list[i+1]  

            mask_num = target_mask[:,i,:]
            mask_num_expanded = mask_num.unsqueeze(-1).expand(b, img_len, ref_len) 

            mask = (target_mask[:,i,:]>0) 
            mask_expanded = mask.unsqueeze(-1).expand(b, img_len, ref_len) 
            attn_mask[:, start_w:start_w+img_len, start_h:start_h+ref_len] = (
                mask_num_expanded * mask_expanded.float()
            )
            mask_expanded = rearrange(mask_expanded, "b h w-> b w h")
            mask_num_expanded = rearrange(mask_num_expanded, "b h w-> b w h")
            attn_mask[:, start_h:start_h+ref_len, start_w:start_w+img_len] = (
                mask_num_expanded * mask_expanded.float()
            )

            start_h += ref_len
            start_h_fg_txt += txt_len
        

        if self.txt_match_ref: 
            attn_mask[:, ref_start:mask_len, 0:txt_len] = 1
            attn_mask[:, 0:txt_len, ref_start:mask_len] = 1

        #self.save_img(attn_mask,attn_len) # visualize attn mask
        attn_mask = torch.log(attn_mask + 1e-5)
        attn_mask = repeat(attn_mask, 'b d c->b h d c',h=24)

        if not self.use_attn_mask:
            attn_mask[:] = 1
        return img, txt, ids, img_end, attn_mask



