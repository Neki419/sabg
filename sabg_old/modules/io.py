from pathlib import Path
import json
import pandas as pd
from typing import Union, List, Dict, Optional
import cv2
import numpy as np
import colorsys
import torch


def load_image(path: Union[str, Path]) -> np.ndarray:
    path = Path(path)
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Unable to read image at {path}")
    return image


def to_tensor(image_bgr: np.ndarray) -> torch.Tensor:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_float = image_rgb.astype(np.float32) / 255.0
    tensor = torch.from_numpy(image_float).permute(2, 0, 1).contiguous()
    return tensor


def get_distinct_colors(n: int) -> List[tuple[int, int, int]]:
    if n <= 0:
        return []
    hues = [i / n for i in range(n)]
    return [
        tuple(int(c * 255) for c in reversed(colorsys.hsv_to_rgb(h, 1, 1)))
        for h in hues
    ]


def draw_no_objects_overlay(image_bgr: np.ndarray) -> np.ndarray:
    """
    Draw a 'NO OBJECTS' watermark on the image.
    Returns a new image.
    """
    img = image_bgr.copy()
    h, w = img.shape[:2]

    text = "NO OBJECTS"
    font = cv2.FONT_HERSHEY_SIMPLEX

    scale = max(1.0, min(w, h) / 600)
    thickness = int(max(2, scale * 2))

    (text_w, text_h), _ = cv2.getTextSize(text, font, scale, thickness)
    x = (w - text_w) // 2
    y = (h + text_h) // 2

    cv2.putText(
        img,
        text,
        (x + 2, y + 2),
        font,
        scale,
        (0, 0, 0),
        thickness + 2,
        lineType=cv2.LINE_AA
    )

    cv2.putText(
        img,
        text,
        (x, y),
        font,
        scale,
        (0, 0, 255),
        thickness,
        lineType=cv2.LINE_AA
    )

    return img


def make_overlay(
    image_bgr: np.ndarray,
    instances: List[Dict],
    draw_id: bool = False,
    draw_back: bool = False,
    contour_thickness: int = 2,
    id_thickness: int = 2,
    background_thickness: int = 1,
) -> np.ndarray:
    """
    Build overlay image in memory and return it.

    Parameters
    ----------
    image_bgr : np.ndarray
        Source image in BGR format.
    instances : List[Dict]
        Predicted instances with masks and optional background info.
    draw_id : bool
        Whether to draw instance IDs.
    draw_back : bool
        Whether to draw background circles.
    contour_thickness : int
        Thickness of mask contours.
    id_thickness : int
        Thickness of ID text stroke.
    background_thickness : int
        Thickness of background circle stroke.
    """
    if not instances:
        return image_bgr.copy()

    overlay = image_bgr.copy()
    colors = get_distinct_colors(len(instances))

    for i, inst in enumerate(instances):
        color = colors[i % len(colors)]

        contours, _ = cv2.findContours(
            inst["mask"].astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(overlay, contours, -1, color, contour_thickness)

        if contours and draw_id:
            M = cv2.moments(contours[0])
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                cv2.putText(
                    overlay,
                    str(inst["id"]),
                    (cx, cy),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.5,
                    (0, 0, 0),
                    id_thickness,
                    lineType=cv2.LINE_AA,
                )

        if draw_back and "background" in inst and inst["background"] is not None:
            bg = inst["background"]
            center = tuple(map(int, bg["center"]))
            radius = int(bg["radius"])
            cv2.circle(
                overlay,
                center,
                radius,
                (0, 0, 0),
                background_thickness,
                lineType=cv2.LINE_AA,
            )

    blended = cv2.addWeighted(image_bgr, 0.6, overlay, 0.4, 0)
    return blended


def save_overlay(
    image_bgr: np.ndarray,
    instances: List[Dict],
    out_path: Path,
    draw_id: bool = False,
    draw_back: bool = False,
    contour_thickness: int = 2,
    id_thickness: int = 2,
    background_thickness: int = 1,
) -> None:
    blended = make_overlay(
        image_bgr,
        instances,
        draw_id=draw_id,
        draw_back=draw_back,
        contour_thickness=contour_thickness,
        id_thickness=id_thickness,
        background_thickness=background_thickness,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), blended)


def make_binary_masks(
    preds: List[Dict],
    draw_id: bool = False,
    id_thickness: int = 1,
) -> Optional[np.ndarray]:
    """
    Build RGB masks canvas in memory and return it.

    Parameters
    ----------
    preds : List[Dict]
        Predicted instances with binary masks.
    draw_id : bool
        Whether to draw instance IDs on the mask canvas.
    id_thickness : int
        Thickness of the ID text stroke.
    """
    if not preds:
        return None

    h, w = preds[0]["mask"].shape
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    colors = get_distinct_colors(len(preds))

    for i, inst in enumerate(preds):
        mask = inst["mask"]
        color = colors[i % len(colors)]

        for c in range(3):
            canvas[:, :, c][mask.astype(bool)] = color[c]

        ys, xs = np.nonzero(mask)
        if draw_id and len(xs) > 0 and len(ys) > 0:
            cx = int(xs.mean())
            cy = int(ys.mean())
            cv2.putText(
                canvas,
                str(inst["id"]),
                (cx, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (0, 0, 0),
                id_thickness,
                lineType=cv2.LINE_AA,
            )

    return canvas


def save_binary_masks(
    preds: List[Dict],
    out_path: Path,
    draw_id: bool = False,
    id_thickness: int = 1,
) -> None:
    canvas = make_binary_masks(preds, draw_id=draw_id, id_thickness=id_thickness)
    if canvas is None:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def save_metrics(
    preds: List[Dict],
    folder: str,
    image_name: str,
    metrics_path: Path,
) -> None:
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    records = [{
        "folder": folder,
        "image": image_name,
        "id": inst["id"],
        "csi": inst["csi"],
        "bsi": inst["bsi"],
        "bgav": inst["bgav"],
    } for inst in preds]
    df_new = pd.DataFrame(records)

    if metrics_path.exists():
        if metrics_path.suffix == ".csv":
            df_old = pd.read_csv(metrics_path)
            df_old = df_old[~((df_old["folder"] == folder) & (df_old["image"] == image_name))]
            df_result = pd.concat([df_old, df_new], ignore_index=True)
            df_result.to_csv(metrics_path, index=False)
        elif metrics_path.suffix in [".xls", ".xlsx"]:
            df_old = pd.read_excel(metrics_path)
            df_old = df_old[~((df_old["folder"] == folder) & (df_old["image"] == image_name))]
            df_result = pd.concat([df_old, df_new], ignore_index=True)
            df_result.to_excel(metrics_path, index=False)
        else:
            raise ValueError("Unsupported file extension. Use .csv or .xlsx")
    else:
        if metrics_path.suffix == ".csv":
            df_new.to_csv(metrics_path, index=False)
        elif metrics_path.suffix in [".xls", ".xlsx"]:
            df_new.to_excel(metrics_path, index=False)
        else:
            raise ValueError("Unsupported file extension. Use .csv or .xlsx")


def _next_id(items: list[dict]) -> int:
    return (max((it["id"] for it in items), default=0) + 1) if items else 1


def _mask_to_polygons(mask: np.ndarray) -> list[list[float]]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for cnt in contours:
        if len(cnt) < 6:
            continue
        poly = cnt.flatten().astype(float).tolist()
        polygons.append(poly)
    return polygons


def append_to_coco(
    preds: List[Dict],
    img_rel_path: str,
    ann_path: Path | str,
    img_shape: tuple[int, int]
) -> None:
    ann_path = Path(ann_path)

    with ann_path.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    coco.setdefault("images", [])
    coco.setdefault("annotations", [])

    img_entry = next(
        (img for img in coco["images"] if img["file_name"] == img_rel_path),
        None,
    )

    if img_entry is not None:
        img_id = img_entry["id"]
        coco["annotations"] = [
            ann for ann in coco["annotations"] if ann["image_id"] != img_id
        ]
    else:
        img_id = _next_id(coco["images"])
        h, w = img_shape
        coco["images"].append(
            {
                "id": img_id,
                "width": w,
                "height": h,
                "file_name": img_rel_path,
                "license": 0,
                "flickr_url": "",
                "coco_url": "",
                "date_captured": 0,
            }
        )

    ann_id = _next_id(coco["annotations"])
    for inst in preds:
        mask = inst["mask"]
        area = int(mask.sum())
        x1, y1, x2, y2 = inst["box"]
        bbox = [int(x1), int(y1), int(x2 - x1), int(y2 - y1)]
        segm = _mask_to_polygons(mask)

        coco["annotations"].append(
            {
                "id": ann_id,
                "image_id": img_id,
                "category_id": 1,
                "segmentation": segm,
                "area": area,
                "bbox": bbox,
                "iscrowd": 0,
            }
        )
        ann_id += 1

    with ann_path.open("w", encoding="utf-8") as f:
        json.dump(coco, f, ensure_ascii=False, indent=2)