
# Import spaces before torch for Hugging Face ZeroGPU compatibility
import spaces

import os
import gradio as gr
import torch
import numpy as np
import cv2
import segmentation_models_pytorch as smp

from PIL import Image


# =====================================
# CONFIGURATION
# =====================================

MODEL_PATH = "unet-effnetb0-long.pt"

IMAGE_HEIGHT = 128
IMAGE_WIDTH = 800

DEFECT_CLASSES = [
    "defect_a",
    "defect_b",
    "defect_c",
    "defect_d"
]

THRESHOLD = 0.5

MIN_SIZES = [100, 200, 100, 25]

# Use CPU to avoid ZeroGPU CUDA initialization errors
DEVICE = "cpu"


# =====================================
# LOAD EFFICIENTNET-B0 MODEL
# =====================================

def load_model():

    model = smp.Unet(
        encoder_name="efficientnet-b0",
        encoder_weights=None,
        in_channels=1,
        classes=4,
        activation=None
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=False
    )

    # Extract model weights from checkpoint
    if "state" in checkpoint:
        state_dict = checkpoint["state"]

    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]

    elif "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]

    else:
        state_dict = checkpoint

    # Remove DataParallel prefix if present
    state_dict = {
        key.replace("module.", "", 1): value
        for key, value in state_dict.items()
    }

    model.load_state_dict(state_dict, strict=True)

    model.to("cpu")
    model.eval()

    return model


if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

model = load_model()


# =====================================
# REMOVE SMALL DEFECT REGIONS
# =====================================

def filter_small_regions(mask, min_size):

    mask = mask.astype(np.uint8)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8
    )

    filtered = np.zeros_like(mask)

    for i in range(1, count):

        area = stats[i, cv2.CC_STAT_AREA]

        if area >= min_size:
            filtered[labels == i] = 1

    return filtered


# =====================================
# DEFECT PREDICTION
# =====================================

def predict_defects(image):

    if image is None:
        raise gr.Error("Please upload a steel surface image.")

    image = image.convert("L")

    if image.size != (IMAGE_WIDTH, IMAGE_HEIGHT):
        raise gr.Error(
            "Please upload an image of size 800 x 128 pixels."
        )

    # Normalize image
    image_array = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

    # Convert to tensor
    tensor = torch.from_numpy(
        image_array
    ).unsqueeze(0).unsqueeze(0).to(DEVICE)

    # Test-time augmentation
    with torch.inference_mode():

        # Original prediction
        pred_original = torch.sigmoid(model(tensor))

        # Horizontal flip
        horizontal = torch.flip(tensor, dims=[3])

        pred_horizontal = torch.sigmoid(
            model(horizontal)
        )

        pred_horizontal = torch.flip(
            pred_horizontal,
            dims=[3]
        )

        # Vertical flip
        vertical = torch.flip(tensor, dims=[2])

        pred_vertical = torch.sigmoid(
            model(vertical)
        )

        pred_vertical = torch.flip(
            pred_vertical,
            dims=[2]
        )

        # Average predictions
        predictions = (
            pred_original +
            pred_horizontal +
            pred_vertical
        ) / 3.0

    predictions = predictions[0].cpu().numpy()

    # =================================
    # INDIVIDUAL DEFECT MASKS
    # =================================

    output_masks = []
    detected_classes = []
    final_masks = []

    for i, class_name in enumerate(DEFECT_CLASSES):

        mask = (
            predictions[i] >= THRESHOLD
        ).astype(np.uint8)

        mask = filter_small_regions(
            mask,
            MIN_SIZES[i]
        )

        final_masks.append(mask)

        if mask.sum() > 0:
            detected_classes.append(class_name)

        mask_image = Image.fromarray(
            mask * 255
        ).convert("RGB")

        output_masks.append(
            (mask_image, class_name)
        )

    # =================================
    # CREATE COLORED OVERLAY
    # =================================

    original = np.array(
        image.convert("RGB")
    )

    overlay = original.copy()

    colors = [
        (255, 0, 0),      # Red: defect_a
        (0, 255, 0),      # Green: defect_b
        (0, 100, 255),    # Blue: defect_c
        (255, 255, 0)     # Yellow: defect_d
    ]

    for i, mask in enumerate(final_masks):

        overlay[mask == 1] = (
            0.5 * overlay[mask == 1] +
            0.5 * np.array(colors[i])
        ).astype(np.uint8)

    overlay_image = Image.fromarray(overlay)

    # Detection summary
    if detected_classes:

        result = (
            "Detected defects: " +
            ", ".join(detected_classes)
        )

    else:
        result = "No defects detected."

    return overlay_image, output_masks, result


# =====================================
# GRADIO WEB APPLICATION
# =====================================

with gr.Blocks(
    title="Industrial Surface Defect Detection",
    theme=gr.themes.Soft()
) as demo:

    gr.Markdown(
        """
        # Industrial Surface Defect Detection

        ### Deep Learning Based Steel Surface Inspection

        Upload a steel surface image to detect and segment
        defects using U-Net with an EfficientNet-B0 encoder.

        **Input Size:** 800 × 128 pixels

        **Model:** EfficientNet-B0
        """
    )

    with gr.Row():

        input_image = gr.Image(
            label="Upload Steel Image",
            type="pil"
        )

        output_image = gr.Image(
            label="Defect Detection Result",
            type="pil"
        )

    detect_button = gr.Button(
        "Detect Defects",
        variant="primary"
    )

    result_text = gr.Textbox(
        label="Detection Summary"
    )

    output_gallery = gr.Gallery(
        label="Individual Defect Masks",
        columns=2,
        height="auto"
    )

    detect_button.click(
        fn=predict_defects,
        inputs=input_image,
        outputs=[
            output_image,
            output_gallery,
            result_text
        ]
    )

    gr.Markdown(
        """
        ### Defect Color Guide

        - Red: defect_a
        - Green: defect_b
        - Blue: defect_c
        - Yellow: defect_d

        ---
        **Powered by PyTorch, U-Net, EfficientNet-B0 and Gradio**
        """
    )


# =====================================
# LAUNCH APPLICATION
# =====================================

if __name__ == "__main__":
    demo.launch()
