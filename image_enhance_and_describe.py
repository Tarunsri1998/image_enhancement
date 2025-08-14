from PIL import Image
import torch
from RealESRGAN import RealESRGAN
from transformers import BlipProcessor, BlipForConditionalGeneration
import sys
import traceback

def enhance_image(input_path, output_path):
    try:
        print("[INFO] Starting enhance_image")
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"[INFO] Using device: {device}")
        
        # Check available GPU memory
        if device.type == 'cuda':
            print(f"[INFO] GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        
        model = RealESRGAN(device, scale=4)
        print("[INFO] Model initialized")
        
        model.load_weights(
            r"C:\Users\LENOVO\Downloads\RealESRGAN_x4plus (1).pth",
            download=False
        )
        print("[INFO] Weights loaded")
        
        
        image = Image.open(input_path).convert('RGB')
        print(f"[INFO] Image opened: {input_path}")
        
        sr_image = model.predict(image)
        print("[INFO] Image enhanced")
        
        sr_image.save(output_path)
        print(f"[INFO] Enhanced image saved as {output_path}")
        return output_path
    except Exception as e:
        print(f"[ERROR] Failed in enhance_image: {str(e)}")
        traceback.print_exc()
        sys.exit(1)

def describe_image(image_path):
    try:
        print("[INFO] Starting describe_image")
        processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
        print("[INFO] BLIP models loaded")
        
        image = Image.open(image_path).convert("RGB")
        print(f"[INFO] Image opened for captioning: {image_path}")
        
        inputs = processor(images=image, return_tensors="pt")
        out = model.generate(**inputs)
        caption = processor.decode(out[0], skip_special_tokens=True)
        print("[INFO] Caption generated")
        return caption
    except Exception as e:
        print(f"[ERROR] Failed in describe_image: {str(e)}")
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    input_image = r"C:\Users\LENOVO\Pictures\Kiran.jpeg"
    enhanced_image = "enhanced.jpg"
    
    try:
        enhanced_path = enhance_image(input_image, enhanced_image)
        caption = describe_image(enhanced_path)
        print(f"[INFO] Image Description: {caption}")
    except Exception as e:
        print(f"[ERROR] Main execution failed: {str(e)}")
        traceback.print_exc()




# from PIL import Image
# import torch
# from RealESRGAN import RealESRGAN
# from transformers import BlipProcessor, BlipForConditionalGeneration

# def enhance_image(input_path, output_path):
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     model = RealESRGAN(device, scale=4)
#     model.load_weights(
#         r"C:\Users\LENOVO\Downloads\RealESRGAN_x4plus (1).pth",
#         download=False
#     )

#     image = Image.open(input_path).convert('RGB')
#     sr_image = model.predict(image)
#     sr_image.save(output_path)
#     print(f"[INFO] Enhanced image saved as {output_path}")
#     return output_path

# def describe_image(image_path):
#     processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
#     model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

#     image = Image.open(image_path).convert("RGB")
#     inputs = processor(images=image, return_tensors="pt")
#     out = model.generate(**inputs)
#     caption = processor.decode(out[0], skip_special_tokens=True)
#     return caption

# if __name__ == "__main__":
#     input_image = r"C:\Users\LENOVO\Downloads\original_web.jpg"
#     enhanced_image = "enhanced.jpg"

#     enhanced_path = enhance_image(input_image, enhanced_image)
#     caption = describe_image(enhanced_path)
#     print(f"[INFO] Image Description: {caption}")















# # from PIL import Image
# # import torch
# # from RealESRGAN import RealESRGAN
# # from transformers import BlipProcessor, BlipForConditionalGeneration


# # # -----------------------
# # # 1. Image Enhancement
# # # -----------------------
# # def enhance_image(input_path, output_path):
# #     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# #     model = RealESRGAN(device, scale=4)
# #     model.load_weights(r'D:\Photo_enhancement\newfile_code\realesr-general-x4v3.pth')  # Download from Real-ESRGAN GitHub

# #     image = Image.open(input_path).convert('RGB')
# #     sr_image = model.predict(image)
# #     sr_image.save(output_path)
# #     print(f"[INFO] Enhanced image saved as {output_path}")
# #     return output_path

# # # -----------------------
# # # 2. Image Description
# # # -----------------------
# # def describe_image(image_path):
# #     processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
# #     model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

# #     image = Image.open(image_path).convert("RGB")
# #     inputs = processor(images=image, return_tensors="pt")
# #     out = model.generate(**inputs)
# #     caption = processor.decode(out[0], skip_special_tokens=True)
# #     return caption

# # # -----------------------
# # # Main Script
# # # -----------------------
# # if __name__ == "__main__":
# #     input_image = r"C:\Users\LENOVO\Downloads\original_web.jpg"     # Your original image file
# #     enhanced_image = "enhanced.jpg"

# #     # Step 1: Enhance
# #     enhanced_path = enhance_image(input_image, enhanced_image)

# #     # Step 2: Describe
# #     caption = describe_image(enhanced_path)
# #     print(f"[INFO] Image Description: {caption}")
