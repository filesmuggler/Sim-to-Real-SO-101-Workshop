# SPDX-License-Identifier: Apache-2.0
"""LeRobot camera plugin: an OpenCV camera captured at one mode and downscaled to the dataset standard's size.

For cameras without the native mode of the standard (``dataset_spec.CAMERAS``), e.g. a wrist camera with 1280x720 but
no 640x360. LeRobot 0.6.1 finds it with ``--robot.discover_packages_path=so101_real.cameras`` and builds
``ResizedOpenCVCamera`` by looking up the config's class name in the package above this module (``so101_real.cameras``).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
from lerobot.cameras.configs import CameraConfig, Cv2Rotation
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig


@CameraConfig.register_subclass("opencv_resized")
@dataclass
class ResizedOpenCVCameraConfig(OpenCVCameraConfig):
    """``capture_width`` x ``capture_height`` is the camera's mode, ``width`` x ``height`` the recorded size."""

    capture_width: int | None = None
    capture_height: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if not all((self.width, self.height, self.capture_width, self.capture_height)):
            raise ValueError("opencv_resized needs width, height, capture_width and capture_height")
        if self.capture_width * self.height != self.capture_height * self.width:
            raise ValueError(f"capture {self.capture_width}x{self.capture_height} and output {self.width}x{self.height} "
                             "have different aspect ratios: the resize would distort the image")
        if self.capture_width < self.width:
            raise ValueError("opencv_resized only downscales: the capture mode is smaller than the output")
        if self.rotation not in (Cv2Rotation.NO_ROTATION, Cv2Rotation.ROTATE_180):
            raise ValueError("opencv_resized supports rotation 0 and 180 only")


class ResizedOpenCVCamera(OpenCVCamera):
    config: ResizedOpenCVCameraConfig

    def _reset_connection_settings(self) -> None:
        super()._reset_connection_settings()
        self.capture_width, self.capture_height = self.config.capture_width, self.config.capture_height

    def _postprocess_image(self, image):
        # the parent checks the raw frame against the capture mode, then converts the color and rotates
        frame = super()._postprocess_image(image)
        return cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
