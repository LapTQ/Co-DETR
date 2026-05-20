# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import os
from tqdm import tqdm
from argparse import ArgumentParser

import cv2

from mmdet.apis import (
    async_inference_detector,
    inference_detector,
    init_detector,
    show_result_pyplot,
)
from projects import *


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("img", help="Image file")
    parser.add_argument("config", help="Config file")
    parser.add_argument("checkpoint", help="Checkpoint file")
    parser.add_argument("--out-file", default=None, help="Path to output file")
    parser.add_argument("--device", default="cuda:0", help="Device used for inference")
    parser.add_argument(
        "--palette",
        default="coco",
        choices=["coco", "voc", "citys", "random"],
        help="Color palette used for visualization",
    )
    parser.add_argument(
        "--score-thr", type=float, default=0.3, help="bbox score threshold"
    )
    parser.add_argument(
        "--async-test",
        action="store_true",
        help="whether to set async options for async inference.",
    )
    args = parser.parse_args()
    return args


def extend_bbox(x_min, y_min, x_max, y_max, expansion_factor=0.25):
    """
    Extends a bounding box by a given percentage.
    Format expected: [x_min, y_min, x_max, y_max]
    """
    # x_min, y_min, x_max, y_max = bbox

    # Calculate width and height
    w = x_max - x_min
    h = y_max - y_min

    # Calculate offsets (half of the total expansion for each side)
    offset_x = (w * expansion_factor) / 2
    offset_y = (h * expansion_factor) / 2

    # Calculate new coordinates
    new_x_min = int(x_min - offset_x)
    new_y_min = int(y_min - offset_y)
    new_x_max = int(x_max + offset_x)
    new_y_max = int(y_max + offset_y)

    # Optional: Add boundary checks here to ensure new coordinates
    # don't fall outside your image dimensions (e.g., < 0)

    return [new_x_min, new_y_min, new_x_max, new_y_max]


def check_empty(crop, name):
    if crop is None or crop.size == 0:
        print("Warning: Crop at [] is empty. Skipping save.")
    else:
        # 3. Double check dimensions are valid (> 0)
        height, width = crop.shape[:2]
        if height > 0 and width > 0:
            cv2.imwrite(name, crop)
        else:
            print("Invalid crop dimensions.")


def run(config, checkpoint, device, path, name):
    # build the model from a config file and a checkpoint file

    model = init_detector(config, checkpoint, device=device)
    # test a single image
    for img_path in tqdm(os.listdir(path)):
        fout = img_path.split(".")[0] + ".txt"
        os.makedirs("labels", exist_ok=True)
        f = open(os.path.join("labels", fout), "w")
        result = inference_detector(model, os.path.join(path, img_path))
        # show the results
        # print(result[0].shape)
        # print(result)
        img = cv2.imread(os.path.join(path, img_path))
        height, width = img.shape[:2]
        conf_thresh = 0.2
        i = 0
        for x1, y1, x2, y2, score in result[0]:
            if score < conf_thresh:
                continue

            i += 1
            x1 = int(x1)
            y1 = int(y1)
            x2 = int(x2)
            y2 = int(y2)
            w = x2 - x1
            h = y2 - y1
            xc = x1 + w / 2
            yc = y1 + h / 2
            f.write(f"1 {xc / width} {yc / height} {w / width} {h / height}\n") # yolo format


            print(x1, x2, y1, y2, score)
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        img_out_path = os.path.join("output_imgs", img_path)
        os.makedirs(os.path.dirname(img_out_path), exist_ok=True)
        cv2.imwrite(img_out_path, img)
    exit()


def main(args):
    par = args.img.split("/")[-1]
    for path in os.listdir(os.path.join(args.img, "videos")):
        for sub in os.listdir(os.path.join(args.img, "videos", path)):
            img_folder = os.path.join(args.img, "videos", path, sub, "frames")
            name = str(par) + "_" + str(path) + "_" + str(sub) + "_"
            run(args.config, args.checkpoint, args.device, img_folder, name)


if __name__ == "__main__":
    args = parse_args()
    if args.async_test:
        asyncio.run(async_main(args))
    else:
        main(args)
