from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Union, Optional
import json
import tqdm
import pandas as pd
import cv2

from sabg_old.modules.model import Model
from sabg_old.modules.mask_utils import filter_masks, assign_ids
from sabg_old.modules.background import find_background
from sabg_old.modules.metrics import compute_csi_bsi_bgav
from sabg_old.modules.io import (
    load_image,
    save_overlay,
    save_binary_masks,
    make_overlay,
    make_binary_masks,
    draw_no_objects_overlay,
    _mask_to_polygons,
    _next_id,
)


_IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def _collect_images(folder: Path) -> List[Path]:
    images = [p for p in sorted(folder.rglob("*")) if p.suffix.lower() in _IMG_EXT]
    if not images:
        raise FileNotFoundError(f"No images in {folder}")
    return images


def _load_coco(path: Path) -> dict:
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            coco = json.load(f)
    else:
        coco = {
            "info": {},
            "licenses": [],
            "categories": [{"id": 1, "name": "cell"}],
            "images": [],
            "annotations": [],
        }

    coco.setdefault("images", [])
    coco.setdefault("annotations", [])
    return coco


def _process_single_image(
    img_path: Path,
    cfg: Dict,
    model: Model,
) -> Dict:
    """
    Обрабатывает одно изображение и возвращает все данные в памяти.
    Ничего не пишет на диск.
    """
    img_bgr = load_image(img_path)
    preds = model.predict(img_bgr)

    inst = filter_masks(preds, cfg["filter"])
    inst = assign_ids(inst)

    stem = img_path.stem
    h, w = img_bgr.shape[:2]

    if len(inst) == 0:
        fallback_img = draw_no_objects_overlay(img_bgr)
        return {
            "image_name": img_path.name,
            "stem": stem,
            "original_image": cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
            "overlay_image": cv2.cvtColor(fallback_img, cv2.COLOR_BGR2RGB),
            "binary_masks_image": cv2.cvtColor(fallback_img, cv2.COLOR_BGR2RGB),
            "instances": [],
            "metrics_records": [],
            "height": h,
            "width": w,
            "empty": True,
        }

    inst = find_background(img_bgr, inst, cfg["background"])
    inst = compute_csi_bsi_bgav(img_bgr, inst)

    overlay_image = make_overlay(
        img_bgr,
        inst,
        draw_id=cfg["output"]["overlay_draw_id"],
        draw_back=cfg["output"]["overlay_draw_background"],
        id_thickness=3,  # ← увеличили толщину цифр
    )

    binary_masks_image = make_binary_masks(
        inst,
        draw_id=cfg["output"]["binary_mask_draw_id"],
        id_thickness=2,  # ← тоже увеличили
    )

    metrics_records = []
    for obj in inst:
        metrics_records.append({
            "image": img_path.name,
            "id": obj["id"],
            "csi": obj["csi"],
            "bsi": obj["bsi"],
            "bgav": obj["bgav"],
        })

    return {
        "image_name": img_path.name,
        "stem": stem,
        "original_image": cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
        "overlay_image": cv2.cvtColor(overlay_image, cv2.COLOR_BGR2RGB),
        "binary_masks_image": cv2.cvtColor(binary_masks_image, cv2.COLOR_BGR2RGB) if binary_masks_image is not None else None,
        "instances": inst,
        "metrics_records": metrics_records,
        "height": h,
        "width": w,
        "empty": False,
    }


def run_single_image_preview(
    image_path: Union[str, Path],
    cfg: Dict,
    model: Optional[Model] = None,
) -> Dict:
    """
    Тестовый прогон по одному изображению.
    Ничего не пишет на диск.
    Возвращает оригинал, overlay, masks и метрики.
    """
    image_path = Path(image_path)

    if model is None:
        model = Model(
            weights_name=cfg["model"],
            device=cfg["device"],
        )

    result = _process_single_image(image_path, cfg, model)

    df_metrics = pd.DataFrame(result["metrics_records"])
    return {
        "image_name": result["image_name"],
        "original_image": result["original_image"],
        "overlay_image": result["overlay_image"],
        "binary_masks_image": result["binary_masks_image"],
        "metrics_df": df_metrics,
        "empty": result["empty"],
        "instances_count": len(result["instances"]),
    }


def run_pipeline(
    folder_path: Union[str, Path],
    cfg: Dict,
    model: Optional[Model] = None,
) -> Dict:
    folder_path = Path(folder_path)
    images = _collect_images(folder_path)
    folder_name = folder_path.name

    out_root = Path(cfg["paths"]["output_dir"]) / folder_name
    out_root.mkdir(parents=True, exist_ok=True)

    metrics_path = Path(cfg["paths"]["metrics_file_path"])

    if model is None:
        model = Model(
            weights_name=cfg["model"],
            device=cfg["device"],
        )

    all_metrics_records: list[dict] = []

    coco_path = None
    coco_data = None
    next_image_id = 1
    next_ann_id = 1

    if cfg["output"].get("save_annotations", False):
        coco_path = Path(cfg["paths"]["annotations_file_path"])
        coco_data = _load_coco(coco_path)

        valid_names = {f"{folder_name}/{p.name}" for p in images}
        ids_to_remove = {
            img["id"] for img in coco_data["images"]
            if img["file_name"] in valid_names
        }

        coco_data["images"] = [
            img for img in coco_data["images"]
            if img["file_name"] not in valid_names
        ]
        coco_data["annotations"] = [
            ann for ann in coco_data["annotations"]
            if ann["image_id"] not in ids_to_remove
        ]

        next_image_id = _next_id(coco_data["images"])
        next_ann_id = _next_id(coco_data["annotations"])

    processed_images = 0
    empty_images = 0
    saved_files: list[str] = []

    for img_path in tqdm.tqdm(images, desc="inference"):
        result = _process_single_image(img_path, cfg, model)
        processed_images += 1

        stem = result["stem"]
        h = result["height"]
        w = result["width"]
        inst = result["instances"]

        if result["empty"]:
            empty_images += 1

        if cfg["output"]["save_overlay"] and result["overlay_image"] is not None:
            out_path = out_root / f"{stem}_overlay.png"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(
                str(out_path),
                cv2.cvtColor(result["overlay_image"], cv2.COLOR_RGB2BGR)
            )
            saved_files.append(str(out_path))

        if cfg["output"]["save_binary_masks"] and result["binary_masks_image"] is not None:
            out_path = out_root / f"{stem}_masks.png"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(
                str(out_path),
                cv2.cvtColor(result["binary_masks_image"], cv2.COLOR_RGB2BGR)
            )
            saved_files.append(str(out_path))

        for row in result["metrics_records"]:
            all_metrics_records.append({
                "folder": folder_name,
                **row,
            })

        if coco_data is not None and len(inst) > 0:
            img_rel_path = f"{folder_name}/{img_path.name}"
            img_id = next_image_id
            next_image_id += 1

            coco_data["images"].append({
                "id": img_id,
                "width": w,
                "height": h,
                "file_name": img_rel_path,
                "license": 0,
                "flickr_url": "",
                "coco_url": "",
                "date_captured": 0,
            })

            for obj in inst:
                mask = obj["mask"]
                x1, y1, x2, y2 = obj["box"]

                coco_data["annotations"].append({
                    "id": next_ann_id,
                    "image_id": img_id,
                    "category_id": 1,
                    "segmentation": _mask_to_polygons(mask),
                    "area": int(mask.sum()),
                    "bbox": [int(x1), int(y1), int(x2 - x1), int(y2 - y1)],
                    "iscrowd": 0,
                })
                next_ann_id += 1

    df_new = pd.DataFrame(all_metrics_records)

    if metrics_path.exists():
        if metrics_path.suffix == ".csv":
            df_old = pd.read_csv(metrics_path)
            df_old = df_old[df_old["folder"] != folder_name]
            df_result = pd.concat([df_old, df_new], ignore_index=True)
            df_result.to_csv(metrics_path, index=False)
        elif metrics_path.suffix in [".xls", ".xlsx"]:
            df_old = pd.read_excel(metrics_path)
            df_old = df_old[df_old["folder"] != folder_name]
            df_result = pd.concat([df_old, df_new], ignore_index=True)
            df_result.to_excel(metrics_path, index=False)
        else:
            raise ValueError("Unsupported metrics extension")
    else:
        if metrics_path.suffix == ".csv":
            df_new.to_csv(metrics_path, index=False)
        elif metrics_path.suffix in [".xls", ".xlsx"]:
            df_new.to_excel(metrics_path, index=False)
        else:
            raise ValueError("Unsupported metrics extension")

    if coco_data is not None and coco_path is not None:
        with coco_path.open("w", encoding="utf-8") as f:
            json.dump(coco_data, f, ensure_ascii=False, indent=2)

    return {
        "output_dir": str(out_root),
        "metrics_path": str(metrics_path),
        "annotations_path": str(coco_path) if coco_path is not None else None,
        "processed_images": processed_images,
        "empty_images": empty_images,
        "saved_files": saved_files,
    }