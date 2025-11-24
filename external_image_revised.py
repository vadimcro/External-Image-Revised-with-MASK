import folder_paths
from PIL import Image, ImageOps
import numpy as np
import torch

class ComfyUIDeployExternalImageRevised:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "input_id": (
                    "STRING",
                    {"multiline": False, "default": "input_image"},
                ),
            },
            "optional": {
                "default_value": ("IMAGE",),
                "display_name": (
                    "STRING",
                    {"multiline": False, "default": ""},
                ),
                "description": (
                    "STRING",
                    {"multiline": False, "default": ""},
                ),
                "default_value_url": ("STRING", {"image_preview": True, "default": ""}),
            }
        }

    # Output definitions updated to include MASK
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    FUNCTION = "run"
    CATEGORY = "🔗ComfyDeploy"

    def run(self, input_id, default_value=None, display_name=None, description=None, default_value_url=None):
        image_pil = None
        
        # 1. Resolve Input Source (URL vs Base64 vs Input ID)
        urls_to_try = [url for url in [input_id, default_value_url] if url]
        
        for url in urls_to_try:
            try:
                if url.startswith('http'):
                    import requests
                    from io import BytesIO
                    print(f"Fetching image from url: {url}")
                    response = requests.get(url)
                    image_pil = Image.open(BytesIO(response.content))
                    break
                elif url.startswith(('data:image/png;base64,', 'data:image/jpeg;base64,', 'data:image/jpg;base64,')):
                    import base64
                    from io import BytesIO
                    print("Decoding base64 image")
                    base64_image = url[url.find(",")+1:]
                    decoded_image = base64.b64decode(base64_image)
                    image_pil = Image.open(BytesIO(decoded_image))
                    break
            except:
                continue
        
        output_image = None
        output_mask = None

        # 2. Process the loaded PIL image (Logic mirrored from nodes.py LoadImage)
        if image_pil is not None:
            try:
                # Correct orientation
                i = ImageOps.exif_transpose(image_pil)
                
                # Fix for 16-bit/32-bit signed integer images (Mode 'I')
                if i.mode == 'I':
                    i = i.point(lambda i: i * (1 / 255))
                
                # Create Image Tensor (RGB, normalized 0-1)
                image = i.convert("RGB")
                image = np.array(image).astype(np.float32) / 255.0
                output_image = torch.from_numpy(image)[None,]

                # Create Mask Tensor
                # Check for standard Alpha channel
                if 'A' in i.getbands():
                    mask = np.array(i.getchannel('A')).astype(np.float32) / 255.0
                    mask = 1. - torch.from_numpy(mask) # Invert: 1.0 is transparent, 0.0 is opaque
                # Check for Palette-based transparency (e.g., GIFs/indexed PNGs)
                elif i.mode == 'P' and 'transparency' in i.info:
                    mask = np.array(i.convert('RGBA').getchannel('A')).astype(np.float32) / 255.0
                    mask = 1. - torch.from_numpy(mask)
                else:
                    # Fallback: Create empty mask matching image size (0.0 = fully opaque)
                    mask = torch.zeros((i.size[1], i.size[0]), dtype=torch.float32, device="cpu")
                
                output_mask = mask.unsqueeze(0)

            except Exception as e:
                print(f"Error processing image: {e}")
                pass
        
        # 3. Fallback to default_value if available
        if output_image is None and default_value is not None:
            output_image = default_value
            # Create matching empty mask for the default tensor
            output_mask = torch.zeros((default_value.shape[0], default_value.shape[1], default_value.shape[2]), dtype=torch.float32, device="cpu")

        # 4. Final Fail-safe (Return tiny empty tensors to prevent crash)
        if output_image is None:
             output_image = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
             output_mask = torch.zeros((1, 64, 64), dtype=torch.float32)

        return (output_image, output_mask)

# Renamed Mappings
NODE_CLASS_MAPPINGS = {"ComfyUIDeployExternalImageRevised": ComfyUIDeployExternalImageRevised}
NODE_DISPLAY_NAME_MAPPINGS = {"ComfyUIDeployExternalImageRevised": "External Image Revised (ComfyUI Deploy)"}