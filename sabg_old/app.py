from __future__ import annotations

from pathlib import Path
from platformdirs import user_config_dir
from functools import lru_cache
import yaml
import pandas as pd
import torch
import gradio as gr
import cv2

from sabg_old.modules.model import Model
from sabg_old.modules.pipeline import run_pipeline, run_single_image_preview
from sabg_old.modules.io import load_image

import sys
import shutil
from pathlib import Path
from platformdirs import user_config_dir

APP_NAME = "sabg"

def get_config_dir() -> Path:
    return Path(user_config_dir(APP_NAME))

def get_config_path() -> Path:
    return get_config_dir() / "config.yaml"

def get_app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path(__file__).resolve().parents[1]

APP_ROOT = get_app_root()

DEFAULT_CONFIG_PATH = APP_ROOT / "config.yaml"      # дефолтный (внутри приложения)
USER_CONFIG_PATH = Path.home() / "sabg" / "config.yaml"

IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

# ───────────────────────── helpers ─────────────────────────


def detect_devices() -> list[str]:
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.insert(0, "cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devices.append("mps")
    return devices


def default_config() -> dict:
    return {
        "device": "cpu",
        "model": "maskrcnn_finetune_freeze.pth",
        "paths": {
            "output_dir": str(APP_ROOT / "output"),
            "annotations_file_path": str(APP_ROOT / "annotations.json"),
            "metrics_file_path": str(APP_ROOT / "metrics.xlsx"),
        },
        "filter": {
            "min_conf": 0.7,
            "min_area": 200,
            "remove_ripped": True,
            "pixel_thr": 0.5,
        },
        "background": {
            "initial_ring_radius": 40,
            "patch_radius": 15,
            "angle_step": 20,
            "buffer_px": 2,
            "max_ring_radius": 300,
            "ring_step": 5,
        },
        "output": {
            "save_overlay": True,
            "overlay_draw_background": True,
            "overlay_draw_id": True,
            "save_binary_masks": True,
            "binary_mask_draw_id": True,
            "binary_mask_draw_background": True,
            "save_annotations": True,
        },
    }

def ensure_config():
    USER_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not USER_CONFIG_PATH.exists():
        if DEFAULT_CONFIG_PATH.exists():
            shutil.copy(DEFAULT_CONFIG_PATH, USER_CONFIG_PATH)
        else:
            with USER_CONFIG_PATH.open("w") as f:
                yaml.safe_dump(default_config(), f)

    return USER_CONFIG_PATH


def load_yaml_config(config_path: str) -> dict:
    path = Path(config_path).expanduser()
    if not path.exists():
        raise gr.Error(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def save_yaml_config(config_path: str, cfg: dict) -> str:
    path = Path(config_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    return f"Saved config: {path}"

def select_file_from_table(table_data, evt: gr.SelectData):
    import cv2
    from pathlib import Path
    from sabg_old.modules.io import load_image

    if table_data is None:
        return None, "", "No file selected"

    idx = evt.index

    # gradio может прислать tuple/list вида (row, col) или [row, col]
    if isinstance(idx, (tuple, list)):
        row_idx = idx[0]
    else:
        row_idx = idx

    if row_idx is None:
        return None, "", "Invalid row selection"

    if isinstance(table_data, pd.DataFrame):
        if row_idx >= len(table_data):
            return None, "", "Invalid row selection"
        selected_file_path = str(table_data.iloc[row_idx]["full_path"])
    else:
        if row_idx >= len(table_data):
            return None, "", "Invalid row selection"
        row = table_data[row_idx]
        if row is None or len(row) < 2:
            return None, "", "Invalid row data"
        selected_file_path = str(row[1])

    img_bgr = load_image(selected_file_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    return img_rgb, selected_file_path, f"Selected: {Path(selected_file_path).name}"


def build_config_from_form(
    device,
    model_name,
    output_dir,
    annotations_file_path,
    metrics_file_path,
    min_conf,
    min_area,
    remove_ripped,
    pixel_thr,
    initial_ring_radius,
    patch_radius,
    angle_step,
    buffer_px,
    max_ring_radius,
    ring_step,
    save_overlay,
    overlay_draw_background,
    overlay_draw_id,
    save_binary_masks,
    binary_mask_draw_id,
    binary_mask_draw_background,
    save_annotations,
):
    return {
        "device": device,
        "model": model_name,
        "paths": {
            "output_dir": output_dir,
            "annotations_file_path": annotations_file_path,
            "metrics_file_path": metrics_file_path,
        },
        "filter": {
            "min_conf": float(min_conf),
            "min_area": int(min_area),
            "remove_ripped": bool(remove_ripped),
            "pixel_thr": float(pixel_thr),
        },
        "background": {
            "initial_ring_radius": int(initial_ring_radius),
            "patch_radius": int(patch_radius),
            "angle_step": int(angle_step),
            "buffer_px": int(buffer_px),
            "max_ring_radius": int(max_ring_radius),
            "ring_step": int(ring_step),
        },
        "output": {
            "save_overlay": bool(save_overlay),
            "overlay_draw_background": bool(overlay_draw_background),
            "overlay_draw_id": bool(overlay_draw_id),
            "save_binary_masks": bool(save_binary_masks),
            "binary_mask_draw_id": bool(binary_mask_draw_id),
            "binary_mask_draw_background": bool(binary_mask_draw_background),
            "save_annotations": bool(save_annotations),
        },
    }


def cfg_to_form_values(cfg: dict) -> list:
    return [
        cfg.get("device", "cpu"),
        cfg.get("model", "maskrcnn_weights.pth"),
        cfg["paths"].get("output_dir", ""),
        cfg["paths"].get("annotations_file_path", ""),
        cfg["paths"].get("metrics_file_path", ""),
        cfg["filter"].get("min_conf", 0.7),
        cfg["filter"].get("min_area", 200),
        cfg["filter"].get("remove_ripped", True),
        cfg["filter"].get("pixel_thr", 0.5),
        cfg["background"].get("initial_ring_radius", 40),
        cfg["background"].get("patch_radius", 15),
        cfg["background"].get("angle_step", 20),
        cfg["background"].get("buffer_px", 2),
        cfg["background"].get("max_ring_radius", 300),
        cfg["background"].get("ring_step", 5),
        cfg["output"].get("save_overlay", True),
        cfg["output"].get("overlay_draw_background", True),
        cfg["output"].get("overlay_draw_id", True),
        cfg["output"].get("save_binary_masks", True),
        cfg["output"].get("binary_mask_draw_id", True),
        cfg["output"].get("binary_mask_draw_background", True),
        cfg["output"].get("save_annotations", True),
    ]


@lru_cache(maxsize=8)
def get_cached_model(weights_name: str, device: str) -> Model:
    return Model(weights_name=weights_name, device=device)


# ───────────────────────── scan / select ─────────────────────────


def scan_folder(input_path: str):
    folder = Path(input_path).expanduser()

    if not folder.exists():
        raise gr.Error(f"Folder not found: {folder}")
    if not folder.is_dir():
        raise gr.Error(f"Path is not a directory: {folder}")

    files = [p for p in sorted(folder.iterdir()) if p.suffix.lower() in IMG_EXT]

    df = pd.DataFrame(
        [{"file": p.name, "full_path": str(p)} for p in files],
        columns=["file", "full_path"],
    )

    choices = [str(p) for p in files]

    first_value = choices[0] if choices else None
    if first_value:
        img_bgr = load_image(first_value)
        first_image = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    else:
        first_image = None

    status = f"Found {len(files)} image(s) in {folder}"

    # return (
    #     df,
    #     gr.update(choices=choices, value=first_value),
    #     first_image,
    #     first_value if first_value else "",
    #     status,
    # )

    return (
        df,
        first_image,
        first_value if first_value else "",
        status,
    )


def select_file(selected_file_path: str):
    if not selected_file_path:
        return None, "", "No file selected"

    img_bgr = load_image(selected_file_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    return img_rgb, selected_file_path, f"Selected: {Path(selected_file_path).name}"


# ───────────────────────── config actions ─────────────────────────


def load_config_action(config_path: str):
    cfg = load_yaml_config(config_path)
    return [*cfg_to_form_values(cfg), f"Loaded config: {config_path}"]


def save_config_action(
    config_path,
    device,
    model_name,
    output_dir,
    annotations_file_path,
    metrics_file_path,
    min_conf,
    min_area,
    remove_ripped,
    pixel_thr,
    initial_ring_radius,
    patch_radius,
    angle_step,
    buffer_px,
    max_ring_radius,
    ring_step,
    save_overlay,
    overlay_draw_background,
    overlay_draw_id,
    save_binary_masks,
    binary_mask_draw_id,
    binary_mask_draw_background,
    save_annotations,
):
    cfg = build_config_from_form(
        device,
        model_name,
        output_dir,
        annotations_file_path,
        metrics_file_path,
        min_conf,
        min_area,
        remove_ripped,
        pixel_thr,
        initial_ring_radius,
        patch_radius,
        angle_step,
        buffer_px,
        max_ring_radius,
        ring_step,
        save_overlay,
        overlay_draw_background,
        overlay_draw_id,
        save_binary_masks,
        binary_mask_draw_id,
        binary_mask_draw_background,
        save_annotations,
    )
    msg = save_yaml_config(config_path, cfg)
    return msg


# ───────────────────────── preview / full run ─────────────────────────


def preview_single_image_action(
    selected_image_path,
    device,
    model_name,
    output_dir,
    annotations_file_path,
    metrics_file_path,
    min_conf,
    min_area,
    remove_ripped,
    pixel_thr,
    initial_ring_radius,
    patch_radius,
    angle_step,
    buffer_px,
    max_ring_radius,
    ring_step,
    save_overlay,
    overlay_draw_background,
    overlay_draw_id,
    save_binary_masks,
    binary_mask_draw_id,
    binary_mask_draw_background,
    save_annotations,
):
    if not selected_image_path:
        raise gr.Error("Choose image first")

    cfg = build_config_from_form(
        device,
        model_name,
        output_dir,
        annotations_file_path,
        metrics_file_path,
        min_conf,
        min_area,
        remove_ripped,
        pixel_thr,
        initial_ring_radius,
        patch_radius,
        angle_step,
        buffer_px,
        max_ring_radius,
        ring_step,
        save_overlay,
        overlay_draw_background,
        overlay_draw_id,
        save_binary_masks,
        binary_mask_draw_id,
        binary_mask_draw_background,
        save_annotations,
    )

    model = get_cached_model(model_name, device)
    result = run_single_image_preview(selected_image_path, cfg, model=model)

    metrics_df = result["metrics_df"]
    if metrics_df is None or metrics_df.empty:
        metrics_df = pd.DataFrame(columns=["image", "id", "csi", "bsi", "bgav"])

    status = (
        f"Preview done | image={result['image_name']} | "
        f"instances={result['instances_count']} | empty={result['empty']}"
    )

    return (
        result["overlay_image"],
        result["binary_masks_image"],
        metrics_df,
        status,
    )


def full_run_action(
    input_path,
    device,
    model_name,
    output_dir,
    annotations_file_path,
    metrics_file_path,
    min_conf,
    min_area,
    remove_ripped,
    pixel_thr,
    initial_ring_radius,
    patch_radius,
    angle_step,
    buffer_px,
    max_ring_radius,
    ring_step,
    save_overlay,
    overlay_draw_background,
    overlay_draw_id,
    save_binary_masks,
    binary_mask_draw_id,
    binary_mask_draw_background,
    save_annotations,
):
    if not input_path:
        raise gr.Error("Input folder path is required")

    cfg = build_config_from_form(
        device,
        model_name,
        output_dir,
        annotations_file_path,
        metrics_file_path,
        min_conf,
        min_area,
        remove_ripped,
        pixel_thr,
        initial_ring_radius,
        patch_radius,
        angle_step,
        buffer_px,
        max_ring_radius,
        ring_step,
        save_overlay,
        overlay_draw_background,
        overlay_draw_id,
        save_binary_masks,
        binary_mask_draw_id,
        binary_mask_draw_background,
        save_annotations,
    )

    model = get_cached_model(model_name, device)
    result = run_pipeline(input_path, cfg, model=model)

    out_dir = Path(result["output_dir"])
    output_files = sorted(out_dir.glob("*.png")) if out_dir.exists() else []
    output_df = pd.DataFrame(
        [{"file": p.name, "full_path": str(p)} for p in output_files],
        columns=["file", "full_path"],
    )

    download_files = []
    if result.get("metrics_path"):
        download_files.append(result["metrics_path"])
    if result.get("annotations_path"):
        download_files.append(result["annotations_path"])

    status = (
        f"Full run done | processed={result['processed_images']} | "
        f"empty={result['empty_images']} | output={result['output_dir']}"
    )

    return output_df, download_files, status


# ───────────────────────── UI ─────────────────────────


DEVICES = detect_devices()
CONFIG_PATH = ensure_config()
INIT_CFG = load_yaml_config(str(CONFIG_PATH))

with gr.Blocks(title="SABG GUI") as demo:
    gr.Markdown("# SABG GUI")

    with gr.Row():
        config_path = gr.Textbox(
            label="Config file path",
            value=str(CONFIG_PATH),
            scale=5,
            info="Path to a configuration file. You can specify your own custom config. "
                "By default, the config file is located in the application directory."
        )

        with gr.Row():
            with gr.Column():
                load_cfg_btn = gr.Button("Load config")
                gr.Markdown(
                    "Loads settings from the specified config file."
                )

            with gr.Column():
                save_cfg_btn = gr.Button("Save config")
                gr.Markdown(
                    "Saves current settings to the specified config file."
                )

    with gr.Row():
        device = gr.Dropdown(
            choices=DEVICES,
            value=INIT_CFG.get("device", DEVICES[0]),
            label="Compute device",
            info="Select where the model will run. 'CPU' uses the main processor (slower but always available). "
                "'CUDA' uses the GPU (much faster if available). Recommended: use CUDA if your system supports it."
        )

        model_name = gr.Dropdown(
            choices=["maskrcnn_finetune_freeze.pth", "maskrcnn_weights.pth"],
            value=INIT_CFG.get("model", "maskrcnn_weights.pth"),
            label="Model",
            info="Select model weights used for detection. "
                "'maskrcnn_weights.pth' is the base version. "
                "'maskrcnn_finetune_freeze.pth' is a newer fine-tuned version with improved accuracy. "
                "Recommended: use the fine-tuned model."
        )

    gr.Markdown("## Paths")
    input_path = gr.Textbox(
        label="Input folder path",
        value="",
        info="Path to a folder containing input images for processing."
    )
    scan_btn = gr.Button("Scan input folder")

    output_dir = gr.Textbox(
        label="Output folder",
        value=INIT_CFG["paths"]["output_dir"],
        info="Path to a folder where all output images will be saved (overlays and mask images)."
    )

    annotations_file_path = gr.Textbox(
        label="Annotations file path",
        value=INIT_CFG["paths"]["annotations_file_path"],
        info="Full path to the file (including file name) where annotations will be saved in COCO format."
    )

    metrics_file_path = gr.Textbox(
        label="Metrics file path",
        value=INIT_CFG["paths"]["metrics_file_path"],
        info="Full path to the file (including file name) where computed metrics will be saved (CSV or Excel)."
    )

    files_df = gr.Dataframe(
        headers=["file", "full_path"],
        datatype=["str", "str"],
        interactive=False,
        label="Files in input folder",
    )

    # selected_file = gr.Dropdown(
    #     choices=[],
    #     value=None,
    #     label="Choose image from folder",
    # )

    selected_image = gr.Image(
        label="Selected image",
        type="numpy",
        height=320,
    )

    selected_image_path = gr.Textbox(
        label="Selected image path",
        interactive=False,
    )

    with gr.Row():
        preview_btn = gr.Button("Test run for selected image", variant="primary")
        full_run_btn = gr.Button("Full run for folder", variant="primary")

    # with gr.Row():
    #     preview_original = gr.Image(label="Original", type="numpy", height=280)
    #     preview_overlay = gr.Image(label="Overlay", type="numpy", height=280)
    #     preview_masks = gr.Image(label="Binary masks", type="numpy", height=280)

    with gr.Row():
        preview_overlay = gr.Image(label="Overlay", type="numpy", height=280)
        preview_masks = gr.Image(label="Binary masks", type="numpy", height=280)

    preview_metrics = gr.Dataframe(
        headers=["image", "id", "csi", "bsi", "bgav"],
        datatype=["str", "number", "number", "number", "number"],
        interactive=False,
        label="Preview metrics",
    )

    with gr.Accordion("Advanced settings", open=False):

        gr.Markdown("### Detection (object filtering)")

        min_conf = gr.Slider(
            0.0, 1.0,
            value=INIT_CFG["filter"]["min_conf"],
            step=0.01,
            label="Confidence threshold",
            info="Minimum confidence score for detected objects. Lower values = more detections (including noise), higher values = fewer but more reliable detections."
        )

        min_area = gr.Number(
            value=INIT_CFG["filter"]["min_area"],
            precision=0,
            label="Minimum object area (pixels)",
            info="Objects smaller than this size will be removed as noise."
        )

        remove_ripped = gr.Checkbox(
            value=INIT_CFG["filter"]["remove_ripped"],
            label="Remove incomplete objects",
            info="Removes objects that are cut off at the image borders."
        )

        pixel_thr = gr.Slider(
            0.0, 1.0,
            value=INIT_CFG["filter"]["pixel_thr"],
            step=0.01,
            label="Mask threshold",
            info="Threshold for converting predicted mask probabilities into binary masks. Higher values = stricter masks."
        )

        gr.Markdown("### Background estimation")

        initial_ring_radius = gr.Number(
            value=INIT_CFG["background"]["initial_ring_radius"],
            precision=0,
            label="Initial background search radius",
            info="Starting distance from object center to search for background pixels."
        )

        patch_radius = gr.Number(
            value=INIT_CFG["background"]["patch_radius"],
            precision=0,
            label="Background patch size",
            info="Size of the local area used to estimate background intensity."
        )

        angle_step = gr.Number(
            value=INIT_CFG["background"]["angle_step"],
            precision=0,
            label="Angle step (degrees)",
            info="Angular step when scanning around the object for background estimation."
        )

        buffer_px = gr.Number(
            value=INIT_CFG["background"]["buffer_px"],
            precision=0,
            label="Object margin (pixels)",
            info="Extra padding around object to avoid including object pixels in background estimation."
        )

        max_ring_radius = gr.Number(
            value=INIT_CFG["background"]["max_ring_radius"],
            precision=0,
            label="Maximum search radius",
            info="Maximum distance to search for background if initial attempts fail."
        )

        ring_step = gr.Number(
            value=INIT_CFG["background"]["ring_step"],
            precision=0,
            label="Radius step",
            info="Step size for expanding the search radius during background estimation."
        )

    with gr.Accordion("Output options", open=False):

        save_overlay = gr.Checkbox(
            value=INIT_CFG["output"]["save_overlay"],
            label="Save overlay image",
            info="Saves the original image with detected object contours and optional labels drawn on top."
        )

        overlay_draw_background = gr.Checkbox(
            value=INIT_CFG["output"]["overlay_draw_background"],
            label="Show background circles on overlay",
            info="Draws background estimation circles on the overlay image."
        )

        overlay_draw_id = gr.Checkbox(
            value=INIT_CFG["output"]["overlay_draw_id"],
            label="Show object IDs on overlay",
            info="Draws object ID numbers on the overlay image."
        )

        save_binary_masks = gr.Checkbox(
            value=INIT_CFG["output"]["save_binary_masks"],
            label="Save binary mask image",
            info="Saves a mask-only image where each detected object is shown as a separate colored region."
        )

        binary_mask_draw_id = gr.Checkbox(
            value=INIT_CFG["output"]["binary_mask_draw_id"],
            label="Show object IDs on mask image",
            info="Draws object ID numbers on the binary mask image."
        )

        binary_mask_draw_background = gr.Checkbox(
            value=INIT_CFG["output"]["binary_mask_draw_background"],
            label="Show background circles on mask image",
            info="Reserved option for displaying background estimation on the mask image, if supported in the current rendering pipeline."
        )

        save_annotations = gr.Checkbox(
            value=INIT_CFG["output"]["save_annotations"],
            label="Save COCO annotations",
            info="Saves detected objects in COCO annotation format for further analysis or dataset use."
        )

    output_files_df = gr.Dataframe(
        headers=["file", "full_path"],
        datatype=["str", "str"],
        interactive=False,
        label="Full run output files",
    )

    downloads = gr.File(label="Downloads")
    status_box = gr.Textbox(label="Status", interactive=False)

    form_inputs = [
        device,
        model_name,
        output_dir,
        annotations_file_path,
        metrics_file_path,
        min_conf,
        min_area,
        remove_ripped,
        pixel_thr,
        initial_ring_radius,
        patch_radius,
        angle_step,
        buffer_px,
        max_ring_radius,
        ring_step,
        save_overlay,
        overlay_draw_background,
        overlay_draw_id,
        save_binary_masks,
        binary_mask_draw_id,
        binary_mask_draw_background,
        save_annotations,
    ]

    load_cfg_btn.click(
        fn=load_config_action,
        inputs=[config_path],
        outputs=[
            device,
            model_name,
            output_dir,
            annotations_file_path,
            metrics_file_path,
            min_conf,
            min_area,
            remove_ripped,
            pixel_thr,
            initial_ring_radius,
            patch_radius,
            angle_step,
            buffer_px,
            max_ring_radius,
            ring_step,
            save_overlay,
            overlay_draw_background,
            overlay_draw_id,
            save_binary_masks,
            binary_mask_draw_id,
            binary_mask_draw_background,
            save_annotations,
            status_box,
        ],
    )

    save_cfg_btn.click(
        fn=save_config_action,
        inputs=[config_path, *form_inputs],
        outputs=[status_box],
    )

    scan_btn.click(
        fn=scan_folder,
        inputs=[input_path],
        outputs=[
            files_df,
            selected_image,
            selected_image_path,
            status_box,
        ],
    )

    files_df.select(
        fn=select_file_from_table,
        inputs=[files_df],
        outputs=[selected_image, selected_image_path, status_box],
    )

    # selected_file.change(
    #     fn=select_file,
    #     inputs=[selected_file],
    #     outputs=[selected_image, selected_image_path, status_box],
    # )

    preview_btn.click(
        fn=preview_single_image_action,
        inputs=[selected_image_path, *form_inputs],
        outputs=[
            preview_overlay,
            preview_masks,
            preview_metrics,
            status_box,
        ],
    )

    full_run_btn.click(
        fn=full_run_action,
        inputs=[input_path, *form_inputs],
        outputs=[output_files_df, downloads, status_box],
    )

def main():
    demo.launch(inbrowser=True, allowed_paths=["/"])

if __name__ == "__main__":
    main()