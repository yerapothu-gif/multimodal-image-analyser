
import os
import glob
import random
import pandas as pd
import torch
from ultralytics import YOLO
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
from collections import Counter
from pycocotools.coco import COCO

# Download COCO validation dataset components if missing locally
if not os.path.exists("val2017"):
    print("Downloading COCO val2017 images...")
    os.system("wget -q http://images.cocodataset.org/zips/val2017.zip")
    os.system("unzip -q val2017.zip")

if not os.path.exists("annotations"):
    print("Downloading COCO annotations...")
    os.system("wget -q http://images.cocodataset.org/annotations/annotations_trainval2017.zip")
    os.system("unzip -q annotations_trainval2017.zip")

# Automatically find annotation file
annotation_files = glob.glob(
    "**/instances_val2017.json",
    recursive=True
)

annFile = annotation_files[0]

print("Using annotation file:", annFile)

# Load models
print("Loading YOLOv8...")
yolo_model = YOLO("yolov8n.pt")

print("Loading BLIP...")
blip_processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

blip_model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

device = "cuda" if torch.cuda.is_available() else "cpu"
blip_model.to(device)

# Initialize COCO API
coco = COCO(annFile)

# Uniform random sampling across dataset cohort
random.seed(42)

image_ids = coco.getImgIds()
sample_ids = random.sample(image_ids, 50)

results_data = []

all_detected_labels = []

successful_images = 0

total_match_rate = 0

print("\nRunning COCO Evaluation Pipeline across 50 Samples...\n")

for count, img_id in enumerate(sample_ids, 1):

    img_info = coco.loadImgs(img_id)[0]

    img_path = f"val2017/{img_info['file_name']}"

    img = Image.open(img_path).convert("RGB")

    # YOLO Detection
    results = yolo_model(img)[0]

    labels = []

    for box in results.boxes:

        confidence = float(box.conf[0])

        if confidence > 0.25:

            cls_id = int(box.cls[0])

            label = yolo_model.names[cls_id]

            labels.append(label)

    unique_labels = list(set(labels))

    all_detected_labels.extend(unique_labels)

    if len(unique_labels) > 0:
        successful_images += 1

    # Ground Truth Labels from COCO
    ann_ids = coco.getAnnIds(imgIds=img_id)

    anns = coco.loadAnns(ann_ids)

    ground_truth_labels = set()

    for ann in anns:

        category_name = coco.loadCats(
            [ann["category_id"]]
        )[0]["name"]

        ground_truth_labels.add(category_name)

    # Label Match Rate
    if len(ground_truth_labels) > 0:

        matches = len(
            ground_truth_labels.intersection(
                set(unique_labels)
            )
        )

        match_rate = (
            matches / len(ground_truth_labels)
        ) * 100

    else:

        match_rate = 0

    total_match_rate += match_rate

    # BLIP Caption
    inputs = blip_processor(
        images=img,
        return_tensors="pt"
    ).to(device)

    caption_ids = blip_model.generate(**inputs)

    caption = blip_processor.decode(
        caption_ids[0],
        skip_special_tokens=True
    )

    # Save Results
    results_data.append({
        "image": img_info["file_name"],
        "objects_detected": len(unique_labels),
        "objects": ", ".join(unique_labels),
        "ground_truth": ", ".join(ground_truth_labels),
        "label_match_rate": round(match_rate, 2),
        "caption": caption
    })

    print(
        f"Processed frame {count}/50 "
        f"(Match Rate: {match_rate:.2f}%)"
    )

# Generate Final Assessment Statistics

total_images = len(sample_ids)

success_rate = (
    successful_images / total_images
) * 100

avg_objects = (
    sum(
        row["objects_detected"]
        for row in results_data
    ) / total_images
)

avg_match_rate = (
    total_match_rate / total_images
)

top_objects = Counter(
    all_detected_labels
).most_common(10)

print("\n====================================")
print("       COCO VALIDATION REPORT       ")
print("====================================")

print(f"Images Evaluated: {total_images}")

print(
    f"Detection Success Rate: "
    f"{success_rate:.2f}%"
)

print(
    f"Average Label Match Rate: "
    f"{avg_match_rate:.2f}%"
)

print(
    f"Average Objects/Image: "
    f"{avg_objects:.2f}"
)

print("\nTop 10 Detected Objects:")

for obj, count in top_objects:
    print(f"- {obj}: {count}")

print("====================================")

# Save Evaluation Performance to Disk

df = pd.DataFrame(results_data)

df.to_csv(
    "results.csv",
    index=False
)

print(
    "\nEvaluation complete. "
    "Performance metrics stored inside results.csv"
)
