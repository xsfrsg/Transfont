import argparse,json,sys
from pathlib import Path
import numpy as np,torch
from PIL import Image
import os

layer = Path(os.environ.get("LAYERDIFFUSE_ROOT", "."))
repo = Path(os.environ.get("LAYERDIFFUSE_REPO", str(layer / "repo")))
sys.path.insert(0, str(repo.resolve()))
from diffusers import AutoencoderKL
from lib_layerdiffuse.vae import TransparentVAE, pad_rgb

def encode_rgba(trans_vae, rgb01: torch.Tensor, alpha: torch.Tensor,
                device: torch.device, pad_rgb) -> torch.Tensor:
    rgba = torch.cat([rgb01, alpha], dim=0).unsqueeze(0)
    feed = rgba.clone()
    feed[:, :3] = feed[:, :3] * 2.0 - 1.0
    premultiplied = feed[:, :3] * alpha.unsqueeze(0).to(feed.device)
    rgba_np = rgba[0].permute(1, 2, 0).float().cpu().numpy()
    padded_np = pad_rgb(rgba_np)
    padded = torch.from_numpy(np.asarray(padded_np)).float().permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        latent = trans_vae.encode(
            feed.to(device), premultiplied.to(device), padded.to(device),
            use_offset=True,
        )
    return latent[0].float().cpu()

p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,required=True); a=p.parse_args()
files=sorted((a.data/'rgba').glob('*.png')); masks=sorted((a.data/'mask').glob('*.png'))
if not files or [x.name for x in files]!=[x.name for x in masks]: raise ValueError('expected matched RGBA and mask images')
output=a.data/'latents_768.npz'
if output.exists(): raise FileExistsError(output)
if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
vae=AutoencoderKL.from_pretrained(os.environ.get("LAYERDIFFUSE_MODEL_DIR", str(layer/"models/FLUX.1-dev")),subfolder='vae',torch_dtype=torch.bfloat16,local_files_only=True)
tv=TransparentVAE(vae,vae.dtype); tv.load_state_dict(torch.load(os.environ.get("LAYERDIFFUSE_TRANSPARENT_VAE", str(layer/"models/layerdiffuse/TransparentVAE.pth")),map_location='cpu'),strict=False); tv.to('cuda').eval()
ztgt=np.empty((len(files),16,96,96),dtype=np.float16); zmask=np.empty_like(ztgt)
for i,(image,mask) in enumerate(zip(files,masks)):
 rgba=np.array(Image.open(image).convert('RGBA')); m=np.array(Image.open(mask).convert('L'))
 if rgba.shape!=(768,768,4) or m.shape!=(768,768): raise ValueError(f'unexpected image size: {image}')
 rgb=torch.from_numpy(rgba[:,:,:3].copy()).permute(2,0,1).float()/255
 alpha=torch.from_numpy(rgba[:,:,3].copy()).unsqueeze(0).float()/255
 mt=torch.from_numpy(m.copy()).unsqueeze(0).float()/255
 ztgt[i]=encode_rgba(tv,rgb,alpha,torch.device('cuda:0'),pad_rgb).numpy().astype(np.float16)
 zmask[i]=encode_rgba(tv,mt.repeat(3,1,1),mt,torch.device('cuda:0'),pad_rgb).numpy().astype(np.float16)
 if (i+1)%50==0: print(f'encoded {i+1}/{len(files)}',flush=True)
np.savez_compressed(output,ztgt=ztgt,zmask=zmask); print(f'encoded {len(files)} saved {output}',flush=True)
