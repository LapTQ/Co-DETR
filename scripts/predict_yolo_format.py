# Copyright (c) OpenMMLab. All rights reserved.
import os
from typing import Optional, List

import cv2
from tqdm import tqdm

from mmdet.apis import (
    inference_detector,
    init_detector,
)
from projects import *


def run(
    config: str,
    checkpoint: str,
    device: str,
    img_dir: str,
    conf_thresh: float,
    include_classes: Optional[List[int]] = None,
    output_dir: Optional[str] = None,
    vis_dir: Optional[str] = None,
    class_id_remap: Optional[dict] = None,
):
    # build the model from a config file and a checkpoint file
    model = init_detector(config, checkpoint, device=device)

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)

    if vis_dir is not None:
        os.makedirs(vis_dir, exist_ok=True)

    for img_name in tqdm(os.listdir(img_dir)):
        if output_dir is not None:
            lbl_name = img_name.split(".")[0] + ".txt"
            f = open(os.path.join(output_dir, lbl_name), "w")

        result = inference_detector(model, os.path.join(img_dir, img_name))

        img = cv2.imread(os.path.join(img_dir, img_name))
        height, width = img.shape[:2]
        for class_id in range(len(result)):
            if include_classes is not None and class_id not in include_classes:
                continue

            for x1, y1, x2, y2, score in result[class_id]:
                if score < conf_thresh:
                    continue

                x1 = int(x1)
                y1 = int(y1)
                x2 = int(x2)
                y2 = int(y2)
                w = x2 - x1
                h = y2 - y1
                xc = x1 + w / 2
                yc = y1 + h / 2

                # Remap class_id if provided
                if class_id_remap is not None and class_id in class_id_remap:
                    class_id = class_id_remap[class_id]

                if output_dir is not None:
                    f.write(
                        f"{class_id} {xc / width} {yc / height} {w / width} {h / height}\n"
                    )  # yolo format

                if vis_dir is not None:
                    cv2.rectangle(
                        img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 1
                    )
                    cv2.putText(
                        img,
                        f"{class_id}:{score:.2f}",
                        (int(x1), int(y1)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 255),
                        1,
                    )

        if output_dir is not None:
            f.close()

        if vis_dir is not None:
            img_out_path = os.path.join(vis_dir, img_name)
            cv2.imwrite(img_out_path, img)


if __name__ == "__main__":
    IMG_DIR = "/mnt/hdd10tb/Users/thuongnh/datasets/test_sat_personhand/images"
    CHECKPOINT_PATH = "epoch_12.pth"
    CONFIG_PATH = "scripts/co_dino_5scale_swin_large_1x_o365tococo_ceot.py"
    DEVICE = "cuda:5"
    CONF_THRESH = 0.2
    INCLUDE_CLASSES: Optional[List[int]] = None  # None means include all classes
    OUTPUT_DIR: Optional[str] = (
        "outputs/labels"  # "/home/laptq/Co-DETR/outputs/predict"
    )
    VIS_DIR: Optional[str] = "outputs/vis"  # "/home/laptq/Co-DETR/outputs/vis"

    CLASS_ID_REMAP: Optional[dict] = {
        0: 1
    }

    run(
        config=CONFIG_PATH,
        checkpoint=CHECKPOINT_PATH,
        device=DEVICE,
        img_dir=IMG_DIR,
        conf_thresh=CONF_THRESH,
        include_classes=INCLUDE_CLASSES,
        output_dir=OUTPUT_DIR,
        vis_dir=VIS_DIR,
        class_id_remap=CLASS_ID_REMAP,
    )
