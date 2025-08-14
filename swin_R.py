import sys
import torch
import cv2
import numpy as np
import os

# Add SwinIR directory to Python path
sys.path.append(r"D:\Photo_enhancement\newfile_code\SwinIR")

from models.network_swinir import SwinIR as net

def enhance_image_swinir(input_path, output_path):
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"[INFO] Using device: {device}")

        # Load SwinIR model (configured for 8x classical SR)
        model = net(
            upscale=8,
            in_chans=3,
            img_size=64,
            window_size=8,
            img_range=1.0,
            depths=[6, 6, 6, 6, 6, 6],
            embed_dim=180,
            num_heads=[6, 6, 6, 6, 6, 6],
            mlp_ratio=2,
            upsampler='pixelshuffle',
            resi_connection='1conv'
        )
        state_dict = torch.load(r"D:\Photo_enhancement\newfile_code\001_classicalSR_DF2K_s64w8_SwinIR-M_x8.pth", map_location=device)
        if 'params' in state_dict:
            state_dict = state_dict['params']
        model.load_state_dict(state_dict)
        model.eval().to(device)
        print("[INFO] SwinIR model loaded")

        # Verify input image exists
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Image file does not exist at {input_path}")
        
        # Load and preprocess image
        image = cv2.imread(input_path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not load image at {input_path}. Check file path, format, or integrity.")
        print(f"[INFO] Image loaded: {input_path}, shape: {image.shape}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 255.0
        image = torch.from_numpy(np.transpose(image, (2, 0, 1))).float().unsqueeze(0).to(device)
        print("[INFO] Image preprocessed")

        # Perform upscaling
        with torch.no_grad():
            output = model(image)
        output = output.squeeze().cpu().numpy()
        output = np.transpose(output, (1, 2, 0))
        output = (output * 255.0).round().astype(np.uint8)
        print("[INFO] Image enhanced")

        # Save output
        output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_path, output)
        print(f"[INFO] Enhanced image saved as {output_path}")
        return output_path
    except Exception as e:
        print(f"[ERROR] Failed in enhance_image_swinir: {str(e)}")
        return None

if __name__ == "__main__":
    input_image = r"C:\Users\LENOVO\Pictures\Kiran.jpeg"
    enhanced_image = r"D:\Photo_enhancement\newfile_code\enhanced_swinir.jpg"
    enhance_image_swinir(input_image, enhanced_image)




# from PIL import Image
# import torch
# import cv2
# import numpy as np
# from SwinIR import SwinIR as net  # Hypothetical import; requires SwinIR repo

# def enhance_image_swinir(input_path, output_path):
#     try:
#         device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#         print(f"[INFO] Using device: {device}")

#         # Load SwinIR model
#         model = net(upscale=4, in_chans=3, img_size=64, window_size=8)
#         model.load_state_dict(torch.load("D:\\Photo_enhancement\\newfile_code\\001_classicalSR_DF2K_s64w8_SwinIR-M_x8.pth", map_location=device))
#         model.eval().to(device)
#         print("[INFO] SwinIR model loaded")

#         # Load and preprocess image
#         image = cv2.imread(input_path, cv2.IMREAD_COLOR)
#         image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
#         image = image.astype(np.float32) / 255.0
#         image = torch.from_numpy(np.transpose(image, (2, 0, 1))).float().unsqueeze(0).to(device)
#         print("[INFO] Image preprocessed")

#         # Perform upscaling
#         with torch.no_grad():
#             output = model(image)
#         output = output.squeeze().cpu().numpy()
#         output = np.transpose(output, (1, 2, 0))
#         output = (output * 255.0).round().astype(np.uint8)
#         print("[INFO] Image enhanced")

#         # Save output
#         output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
#         cv2.imwrite(output_path, output)
#         print(f"[INFO] Enhanced image saved as {output_path}")
#         return output_path
#     except Exception as e:
#         print(f"[ERROR] Failed in enhance_image_swinir: {str(e)}")
#         return None

# # Example usage
# if __name__ == "__main__":
#     input_image = r"C:\Users\LENOVO\Pictures\Kiran.jpeg"
#     enhanced_image = "enhanced_swinir.jpg"
#     enhance_image_swinir(input_image, enhanced_image)




# import sys
# import torch
# import cv2
# import numpy as np

# # Add SwinIR directory to Python path
# sys.path.append(r"D:\Photo_enhancement\newfile_code\SwinIR")

# from models.network_swinir import SwinIR as net

# def enhance_image_swinir(input_path, output_path):
#     try:
#         device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#         print(f"[INFO] Using device: {device}")

#         # Load SwinIR model (configured for 8x classical SR)
#         model = net(
#             upscale=8,
#             in_chans=3,
#             img_size=64,
#             window_size=8,
#             img_range=1.0,
#             depths=[6, 6, 6, 6, 6, 6],
#             embed_dim=180,
#             num_heads=[6, 6, 6, 6, 6, 6],
#             mlp_ratio=2,
#             upsampler='pixelshuffle',
#             resi_connection='1conv'
#         )
#         # Load weights with handling for 'params' key
#         state_dict = torch.load(r"D:\Photo_enhancement\newfile_code\001_classicalSR_DF2K_s64w8_SwinIR-M_x8.pth", map_location=device)
#         if 'params' in state_dict:
#             state_dict = state_dict['params']
#         model.load_state_dict(state_dict)
#         model.eval().to(device)
#         print("[INFO] SwinIR model loaded")

#         # Load and preprocess image
#         image = cv2.imread(input_path, cv2.IMREAD_COLOR)
#         if image is None:
#             raise FileNotFoundError(f"Could not load image at {input_path}")
#         image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
#         image = image.astype(np.float32) / 255.0
#         image = torch.from_numpy(np.transpose(image, (2, 0, 1))).float().unsqueeze(0).to(device)
#         print("[INFO] Image preprocessed")

#         # Perform upscaling
#         with torch.no_grad():
#             output = model(image)
#         output = output.squeeze().cpu().numpy()
#         output = np.transpose(output, (1, 2, 0))
#         output = (output * 255.0).round().astype(np.uint8)
#         print("[INFO] Image enhanced")

#         # Save output
#         output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
#         cv2.imwrite(output_path, output)
#         print(f"[INFO] Enhanced image saved as {output_path}")
#         return output_path
#     except Exception as e:
#         print(f"[ERROR] Failed in enhance_image_swinir: {str(e)}")
#         return None

# if __name__ == "__main__":
#     input_image = r"D:\Photo_enhancement\newfile_code\original_web.jpg"
#     enhanced_image = r"D:\Photo_enhancement\newfile_code\enhanced_swinir.jpg"
#     enhance_image_swinir(input_image, enhanced_image)