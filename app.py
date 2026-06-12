import gradio as gr
import torch
from ultralytics import YOLO
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image, ImageDraw
from collections import Counter

# Load YOLOv8 model pretrained on COCO dataset
yolo_model = YOLO('yolov8n.pt')

# Load BLIP Processor and Model for Image Captioning
blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

# Move models to GPU if available
device = "cuda" if torch.cuda.is_available() else "cpu"
blip_model.to(device)

def analyze_image(input_image):
    if input_image is None:
        return None, "Please upload an image.", ""

    # --- 1. Object Detection (YOLOv8) ---
    yolo_results = yolo_model(input_image)[0]

    print("\n--- DEBUG: ALL RAW DETECTIONS ---")
    for box in yolo_results.boxes:
        cls_id = int(box.cls[0])
        label = yolo_model.names[cls_id]
        confidence = float(box.conf[0])
        print(f"Found object: {label} with confidence: {confidence:.2f}")
    print("---------------------------------\n")

    annotated_img = input_image.copy()
    draw = ImageDraw.Draw(annotated_img)
    detected_objects = []

    for box in yolo_results.boxes:
        cls_id = int(box.cls[0])
        label = yolo_model.names[cls_id]
        confidence = float(box.conf[0])

        # Operational threshold set to 0.25
        if confidence > 0.25:
            detected_objects.append(label)

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            draw.rectangle([x1, y1, x2, y2], outline="red", width=3)

            text_str = f"{label} {confidence:.2f}"
            draw.rectangle([x1, y1 - 15, x1 + 100, y1], fill="red")
            draw.text((x1 + 5, y1 - 15), text_str, fill="white")

    # Fixed: Uses direct Counter instance to prevent collections.Counter NameError
    object_counts = Counter(detected_objects)
    if object_counts:
        detection_summary = ", ".join([f"{count} {obj}(s)" for obj, count in object_counts.items()])
        detection_text = f"Objects Detected: {detection_summary}"
    else:
        detection_text = "Objects Detected: None (above 25% confidence)"

    # --- 2. Image Captioning (BLIP) ---
    inputs = blip_processor(images=input_image, return_tensors="pt").to(device)
    caption_ids = blip_model.generate(**inputs)
    caption = blip_processor.decode(caption_ids[0], skip_special_tokens=True)

    caption_text = f"Scene Description: {caption.capitalize()}."

    return annotated_img, caption_text, detection_text

# Define the Gradio Interface layout
interface = gr.Interface(
    fn=analyze_image,
    inputs=gr.Image(type="pil", label="Upload an Image"),
    outputs=[
        gr.Image(type="pil", label="Annotated Image"),
        gr.Textbox(label="AI Scene Caption"),
        gr.Textbox(label="Object Detection Breakdown")
    ],
    title="Smart Image Analyser",
    description="Upload any image to detect COCO objects using YOLOv8 and get a natural language summary from BLIP."
)

if __name__ == "__main__":
    # Calibrated to listen safely on standard cloud containers like Hugging Face Spaces
    interface.launch(server_name="0.0.0.0", server_port=7860)
