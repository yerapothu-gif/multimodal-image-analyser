# Smart Image Analyser

A multimodal AI application that combines object detection and image captioning.

## Features

* Object detection using YOLOv8
* Scene caption generation using BLIP
* Bounding box visualization
* Interactive Gradio web interface
* COCO validation dataset evaluation
* CSV export of evaluation results

## Models Used

* YOLOv8n (COCO-pretrained)
* BLIP Image Captioning Base

## Architecture

Image → YOLOv8 → Object Detection → BLIP → Scene Caption → Gradio UI

## Evaluation

The system was evaluated on 50 randomly sampled images from the COCO Validation Dataset.

Metrics:

* Detection Success Rate
* Average Objects Detected per Image
* Top Detected Classes

Results are saved to results.csv.

## Tech Stack

Python, PyTorch, YOLOv8, Transformers, BLIP, Gradio, COCO Dataset
