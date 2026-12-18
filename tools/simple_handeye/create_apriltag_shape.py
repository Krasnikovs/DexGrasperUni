import numpy as np
import cv2 as cv
import glob
from os.path import join

import argparse

import detector

def sglob(directory: str, pattern: str):
    return sorted(glob.glob(join(directory, pattern)))

def make_new_shape(path: str, scale: float, shape: np.ndarray):
    tag_params = detector.TagParams().scale(scale, shape)

    cam_params = detector.CameraParams(np.identity(4), detector.Intrinsics.from_handeye(path))
        
    detect = detector.Detector(cam_params, tag_params)

    image_files = sglob(path, "image*/*.png")

    if len(image_files) == 0:
            raise RuntimeError("No input files found. Check directory structure.")

    for image_file in image_files:
        img = cv.imread(image_file, cv.IMREAD_GRAYSCALE)

        success, mutli_points = detect.create_multi_tag_shape_from_img(img)

        if success:
            write(points=mutli_points)
            break

def write( path: str = "./", points = np.zeros):
        
        np.savetxt(join(path, "shape_multi_apriltags.csv"), points, delimiter=",")

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        prog="apriltag_shape",
        usage="apriltag_shape.py [--dir DIR]",
    )

    parser.add_argument(
        "--dir",
        help="recorded data location",
        default="recordings/25_06_06"
    )

    args = parser.parse_args()

    tag_shape = np.loadtxt('shape_apriltag.csv', delimiter=',')

    make_new_shape(args.dir, 1, tag_shape)