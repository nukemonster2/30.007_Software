from report import generate_and_save_report
from compute import compute_session
from heatmap import generate_heatmap
from db import save_session, save_readings, ensure_patient, patient_exists

def capture_back_image(frame, session_id):
    os.makedirs("session_images", exist_ok=True)

    image_path = f"session_images/session_{session_id}_back.png"
    cv2.imwrite(image_path, frame)

    return image_path

def process_session(payload, frame=None,auto_register=False):

    if auto_register:
        ensure_patient(payload["patient_id"])
    elif not patient_exists(payload["patient_id"]):
        raise ValueError(f"Patient {payload['patient_id']} does not exist")

    save_session(payload)
    save_readings(payload)

    if frame is not None:
        image_path = capture_back_image(frame, payload["session_id"])
    else:
        image_path = None
    compute_session(payload["session_id"])

    heatmap_path = generate_heatmap(payload["session_id"])
    generate_and_save_report(payload["session_id"], heatmap_path=heatmap_path)