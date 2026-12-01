import cv2
import os

IMAGE_DIR = "session_images"

os.makedirs(IMAGE_DIR, exist_ok=True)


def capture_back_image(frame, session_id):
    """
    Saves the current camera frame as the reference back image.

    Parameters
    ----------
    frame : np.ndarray
        Current OpenCV frame.
    session_id : int
        Current session ID.

    Returns
    -------
    str
        Path to saved image.
    """

    filename = f"session_{session_id}_back.png"
    path = os.path.join(IMAGE_DIR, filename)

    cv2.imwrite(path, frame)

    print(f"Saved reference image: {path}")

    return path