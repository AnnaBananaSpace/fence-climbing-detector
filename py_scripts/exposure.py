"""Optional bounded luminance correction for dark inputs."""
import cv2


def compensate(image):
    mean = cv2.mean(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))[0]
    if mean >= 70 or mean < 1:
        return image, 1.0
    gain = min(3.2, 110 / mean)
    return cv2.convertScaleAbs(image, alpha=gain), gain
