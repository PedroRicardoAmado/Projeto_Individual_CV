"""Gestão da webcam e preparação dos fotogramas."""

import cv2


class Camera:
    def __init__(self, camera_index=0, mirror=True):
        self.capture = cv2.VideoCapture(camera_index)
        self.mirror = mirror

        if not self.capture.isOpened():
            raise RuntimeError(
                f"Não foi possível abrir a webcam com índice {camera_index}."
            )

        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    def read(self):
        ok, frame = self.capture.read()
        if not ok:
            return None, 0

        if self.mirror:
            frame = cv2.flip(frame, 1)

        # O timestamp é usado pelo modo VIDEO do MediaPipe Tasks.
        timestamp_ms = int(cv2.getTickCount() * 1000 / cv2.getTickFrequency())
        return frame, timestamp_ms

    def close(self):
        if self.capture is not None:
            self.capture.release()
