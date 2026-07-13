# ============================================================
# SMARTVISION AI
# Detection, Batch Processing, Tracking and Analytics System
# ============================================================

import os
import csv
import time
import argparse
from collections import Counter, deque

import cv2
from ultralytics import YOLO


# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL_PATH = "yolo26n.pt"

IMAGE_FOLDER = "images"
VIDEO_FOLDER = "videos"

OUTPUT_FOLDER = "outputs"
IMAGE_OUTPUT_FOLDER = os.path.join(OUTPUT_FOLDER, "images")
VIDEO_OUTPUT_FOLDER = os.path.join(OUTPUT_FOLDER, "videos")
SCREENSHOT_FOLDER = os.path.join(OUTPUT_FOLDER, "screenshots")
CSV_FOLDER = os.path.join(OUTPUT_FOLDER, "analytics")


# Create output folders automatically
for folder in [
    OUTPUT_FOLDER,
    IMAGE_OUTPUT_FOLDER,
    VIDEO_OUTPUT_FOLDER,
    SCREENSHOT_FOLDER,
    CSV_FOLDER
]:
    os.makedirs(folder, exist_ok=True)


# Supported file formats
IMAGE_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
)

VIDEO_EXTENSIONS = (
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".wmv"
)


# ============================================================
# 2. LOAD MODEL
# ============================================================

print("=" * 65)
print("SMARTVISION AI")
print("Detection, Batch Processing, Tracking and Analytics")
print("=" * 65)


if not os.path.exists(MODEL_PATH):

    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )


print("\nLoading AI model...")


model = YOLO(
    MODEL_PATH
)


print("Model loaded successfully.")


# ============================================================
# 3. TEXT SETTINGS
# ============================================================

FONT = cv2.FONT_HERSHEY_SIMPLEX

FONT_SCALE = 0.50

FONT_THICKNESS = 1


# ============================================================
# 3A. DETECTION FILTER SETTINGS
# ============================================================

# The model first returns candidates using a low threshold.
# Final filtering is then applied per class.
MODEL_CANDIDATE_CONFIDENCE = 0.25
NMS_IOU_THRESHOLD = 0.50

# Optional stricter thresholds for classes that commonly create
# false positives in this project's test images.
CLASS_CONFIDENCE_THRESHOLDS = {
    "sports ball": 0.80,
}

# Set to None to allow all COCO classes.
# Example:
# ALLOWED_CLASSES = {"person", "car", "bicycle", "sports ball"}
ALLOWED_CLASSES = None


def get_required_confidence(class_name, default_confidence):
    return CLASS_CONFIDENCE_THRESHOLDS.get(
        class_name,
        default_confidence
    )


# ============================================================
# 4. DRAW CLEAN LABEL
# ============================================================

def draw_label(
    image,
    text,
    x1,
    y1
):

    text_size, baseline = cv2.getTextSize(
        text,
        FONT,
        FONT_SCALE,
        FONT_THICKNESS
    )


    text_width = text_size[0]

    text_height = text_size[1]


    image_height, image_width = image.shape[:2]


    # Keep label inside image horizontally
    label_x = max(
        0,
        min(
            x1,
            image_width - text_width - 8
        )
    )


    # Put label above box when possible
    if (
        y1
        - text_height
        - baseline
        - 8
        >= 0
    ):

        label_y = y1

    else:

        label_y = (
            y1
            + text_height
            + baseline
            + 8
        )


    # Keep label inside image vertically
    label_y = min(
        label_y,
        image_height - 2
    )


    # Black label background
    cv2.rectangle(
        image,

        (
            label_x,
            label_y
            - text_height
            - baseline
            - 5
        ),

        (
            label_x
            + text_width
            + 6,

            label_y
        ),

        (0, 0, 0),

        cv2.FILLED
    )


    # Yellow label text
    cv2.putText(
        image,

        text,

        (
            label_x + 3,
            label_y - baseline - 2
        ),

        FONT,

        FONT_SCALE,

        (0, 255, 255),

        FONT_THICKNESS,

        cv2.LINE_AA
    )


# ============================================================
# 5. DRAW DETECTIONS
# ============================================================

def draw_detections(
    image,
    result,
    default_confidence=0.45,
    print_results=False,
    show_tracking_ids=False
):

    detected_classes = []

    current_track_ids = set()


    if result.boxes is None:

        return (
            image,
            Counter(),
            0,
            current_track_ids
        )


    boxes = result.boxes


    for box in boxes:


        # ----------------------------------------------------
        # BOUNDING BOX
        # ----------------------------------------------------

        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0].tolist()
        )


        # ----------------------------------------------------
        # CLASS INFORMATION
        # ----------------------------------------------------

        class_id = int(
            box.cls[0].item()
        )


        confidence = float(
            box.conf[0].item()
        )


        class_name = model.names[
            class_id
        ]


        # ----------------------------------------------------
        # FINAL CLASS-AWARE FILTERING
        # ----------------------------------------------------

        if (
            ALLOWED_CLASSES is not None
            and class_name not in ALLOWED_CLASSES
        ):
            continue


        required_confidence = get_required_confidence(
            class_name,
            default_confidence
        )


        if confidence < required_confidence:
            continue


        detected_classes.append(
            class_name
        )


        # ----------------------------------------------------
        # TRACKING ID
        # ----------------------------------------------------

        track_id = None


        if (
            show_tracking_ids
            and box.id is not None
        ):

            track_id = int(
                box.id[0].item()
            )


            current_track_ids.add(
                track_id
            )


            label_text = (
                f"{class_name} ID:{track_id}"
            )

        else:

            label_text = class_name


        # ----------------------------------------------------
        # DRAW BOUNDING BOX
        # ----------------------------------------------------

        cv2.rectangle(
            image,

            (x1, y1),

            (x2, y2),

            (255, 255, 255),

            2
        )


        # ----------------------------------------------------
        # DRAW LABEL
        # ----------------------------------------------------

        draw_label(
            image,
            label_text,
            x1,
            y1
        )


        # ----------------------------------------------------
        # OPTIONAL TERMINAL OUTPUT
        # ----------------------------------------------------

        if print_results:

            if track_id is not None:

                print(
                    f"{class_name} "
                    f"ID:{track_id} - "
                    f"{confidence * 100:.2f}%"
                )

            else:

                print(
                    f"{class_name}: "
                    f"{confidence * 100:.2f}%"
                )


    class_counts = Counter(
        detected_classes
    )


    total_objects = len(
        detected_classes
    )


    return (
        image,
        class_counts,
        total_objects,
        current_track_ids
    )


# ============================================================
# 6. DRAW DASHBOARD
# ============================================================

def draw_dashboard(
    frame,
    fps,
    object_count,
    class_counts,
    unique_objects=None
):

    overlay = frame.copy()


    visible_classes = (
        class_counts.most_common(6)
    )


    panel_width = 290


    extra_height = 25 if unique_objects is not None else 0


    panel_height = (
        80
        + extra_height
        + len(visible_classes) * 23
    )


    cv2.rectangle(
        overlay,

        (10, 10),

        (
            panel_width,
            panel_height
        ),

        (0, 0, 0),

        cv2.FILLED
    )


    frame = cv2.addWeighted(
        overlay,
        0.65,
        frame,
        0.35,
        0
    )


    # FPS
    cv2.putText(
        frame,

        f"FPS: {fps:.1f}",

        (20, 35),

        FONT,

        0.55,

        (255, 255, 255),

        1,

        cv2.LINE_AA
    )


    # Current frame objects
    cv2.putText(
        frame,

        f"Current Objects: {object_count}",

        (20, 60),

        FONT,

        0.55,

        (255, 255, 255),

        1,

        cv2.LINE_AA
    )


    y = 85


    # Unique tracked objects
    if unique_objects is not None:

        cv2.putText(
            frame,

            f"Unique Tracks: {unique_objects}",

            (20, y),

            FONT,

            0.55,

            (255, 255, 255),

            1,

            cv2.LINE_AA
        )


        y += 25


    # Class counts
    for class_name, count in visible_classes:

        cv2.putText(
            frame,

            f"{class_name}: {count}",

            (20, y),

            FONT,

            0.50,

            (0, 255, 255),

            1,

            cv2.LINE_AA
        )


        y += 23


    return frame


# ============================================================
# 7. RESIZE IMAGE FOR DISPLAY
# ============================================================

def resize_for_display(
    image,
    max_width=1400,
    max_height=850
):

    height, width = image.shape[:2]


    scale = min(
        max_width / width,
        max_height / height,
        1.0
    )


    if scale < 1.0:

        image = cv2.resize(
            image,

            None,

            fx=scale,

            fy=scale,

            interpolation=cv2.INTER_AREA
        )


    return image


# ============================================================
# 8. PROCESS ONE IMAGE
# ============================================================

def process_single_image(
    image_path,
    confidence=0.45,
    show_window=True,
    print_results=True
):


    if not os.path.exists(
        image_path
    ):

        print(
            "Image not found:",
            image_path
        )

        return None


    image = cv2.imread(
        image_path
    )


    if image is None:

        print(
            "Could not read image:",
            image_path
        )

        return None


    image_name = os.path.basename(
        image_path
    )


    print("\n" + "=" * 65)

    print(
        "Processing:",
        image_name
    )

    print(
        "Confidence threshold:",
        confidence
    )

    print("=" * 65)


    start_time = time.time()


    results = model.predict(
        source=image,
        conf=min(
            MODEL_CANDIDATE_CONFIDENCE,
            confidence
        ),
        iou=NMS_IOU_THRESHOLD,
        verbose=False
    )


    inference_time = (
        time.time() - start_time
    )


    result = results[0]


    annotated_image = image.copy()


    if print_results:

        print("\nDetected Objects")

        print("-" * 45)


    (
        annotated_image,
        class_counts,
        total_objects,
        _
    ) = draw_detections(

        annotated_image,

        result,

        default_confidence=confidence,

        print_results=print_results,

        show_tracking_ids=False
    )


    if print_results:

        print("-" * 45)


    print(
        "Total objects:",
        total_objects
    )


    print(
        f"Inference time: "
        f"{inference_time:.3f} seconds"
    )


    print(
        "Object summary:",
        dict(class_counts)
    )


    # --------------------------------------------------------
    # SAVE OUTPUT
    # --------------------------------------------------------

    name, extension = os.path.splitext(
        image_name
    )


    output_path = os.path.join(
        IMAGE_OUTPUT_FOLDER,
        f"{name}_detected{extension}"
    )


    success = cv2.imwrite(
        output_path,
        annotated_image
    )


    if success:

        print(
            "Saved:",
            output_path
        )

    else:

        print(
            "Could not save:",
            output_path
        )


    # --------------------------------------------------------
    # SHOW IMAGE
    # --------------------------------------------------------

    if show_window:

        display_image = resize_for_display(
            annotated_image
        )


        cv2.imshow(
            "SmartVision AI - Image Detection",
            display_image
        )


        print(
            "\nPress any key to close the image."
        )


        cv2.waitKey(0)

        cv2.destroyAllWindows()


    return {
        "image": image_name,
        "total_objects": total_objects,
        "class_counts": dict(class_counts),
        "inference_time": inference_time,
        "output_path": output_path
    }


# ============================================================
# 9. SINGLE IMAGE MODE
# ============================================================

def detect_image(
    image_path,
    confidence=0.45
):

    process_single_image(
        image_path=image_path,
        confidence=confidence,
        show_window=True,
        print_results=True
    )


# ============================================================
# 10. FOLDER / BATCH IMAGE MODE
# ============================================================

def detect_folder(
    folder_path,
    confidence=0.45
):


    if not os.path.isdir(
        folder_path
    ):

        print(
            "Folder not found:",
            folder_path
        )

        return


    image_files = sorted(
        [
            filename

            for filename
            in os.listdir(folder_path)

            if filename.lower().endswith(
                IMAGE_EXTENSIONS
            )
        ]
    )


    if not image_files:

        print(
            "No supported images found in:",
            folder_path
        )

        return


    print("\n" + "=" * 65)

    print(
        "BATCH IMAGE PROCESSING"
    )

    print(
        "Folder:",
        folder_path
    )

    print(
        "Images found:",
        len(image_files)
    )

    print("=" * 65)


    batch_results = []


    print(
        "\nEach detected image will open one at a time."
    )

    print(
        "Press any key in the image window to continue."
    )


    batch_start = time.time()


    for index, filename in enumerate(
        image_files,
        start=1
    ):


        print(
            f"\n[{index}/{len(image_files)}] "
            f"{filename}"
        )


        image_path = os.path.join(
            folder_path,
            filename
        )


        result = process_single_image(
            image_path=image_path,
            confidence=confidence,
            show_window=True,
            print_results=False
        )


        if result is not None:

            batch_results.append(
                result
            )


    total_time = (
        time.time() - batch_start
    )


    # --------------------------------------------------------
    # SAVE BATCH SUMMARY CSV
    # --------------------------------------------------------

    summary_csv = os.path.join(
        CSV_FOLDER,
        "image_batch_summary.csv"
    )


    with open(
        summary_csv,
        "w",
        newline=""
    ) as csv_file:


        writer = csv.writer(
            csv_file
        )


        writer.writerow(
            [
                "image",
                "total_objects",
                "class_counts",
                "inference_time_seconds",
                "output_path"
            ]
        )


        for result in batch_results:

            writer.writerow(
                [
                    result["image"],
                    result["total_objects"],
                    result["class_counts"],
                    round(
                        result["inference_time"],
                        4
                    ),
                    result["output_path"]
                ]
            )


    print("\n" + "=" * 65)

    print(
        "BATCH PROCESSING COMPLETE"
    )

    print(
        "Images processed:",
        len(batch_results)
    )

    print(
        f"Total time: {total_time:.2f} seconds"
    )

    print(
        "Detected images saved in:",
        IMAGE_OUTPUT_FOLDER
    )

    print(
        "Batch CSV saved:",
        summary_csv
    )

    print("=" * 65)


# ============================================================
# 11. VIDEO / WEBCAM TRACKING
# ============================================================

def detect_video(
    source,
    confidence=0.45,
    save_output=True
):


    # --------------------------------------------------------
    # SOURCE CONFIGURATION
    # --------------------------------------------------------

    if str(source).isdigit():

        video_source = int(source)

        source_name = "webcam"

        is_webcam = True

    else:

        video_source = source

        source_name = os.path.splitext(
            os.path.basename(source)
        )[0]

        is_webcam = False


        if not os.path.exists(
            source
        ):

            print(
                "Video not found:",
                source
            )

            return


    capture = cv2.VideoCapture(
        video_source
    )


    if not capture.isOpened():

        print(
            "Could not open source:",
            source
        )

        return


    # --------------------------------------------------------
    # VIDEO INFORMATION
    # --------------------------------------------------------

    width = int(
        capture.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )


    height = int(
        capture.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )


    input_fps = capture.get(
        cv2.CAP_PROP_FPS
    )


    if input_fps <= 0:

        input_fps = 30.0


    print("\n" + "=" * 65)

    print(
        "TRACKING MODE"
    )

    print(
        "Source:",
        source_name
    )

    print(
        "Resolution:",
        f"{width}x{height}"
    )

    print(
        "Input FPS:",
        round(input_fps, 2)
    )

    print(
        "Confidence:",
        confidence
    )

    print("=" * 65)


    # --------------------------------------------------------
    # VIDEO WRITER
    # --------------------------------------------------------

    output_path = os.path.join(
        VIDEO_OUTPUT_FOLDER,
        f"{source_name}_tracked.mp4"
    )


    writer = None


    if save_output:

        fourcc = cv2.VideoWriter_fourcc(
            *"mp4v"
        )


        writer = cv2.VideoWriter(
            output_path,
            fourcc,
            input_fps,
            (width, height)
        )


    # --------------------------------------------------------
    # CSV ANALYTICS
    # --------------------------------------------------------

    csv_path = os.path.join(
        CSV_FOLDER,
        f"{source_name}_analytics.csv"
    )


    csv_file = open(
        csv_path,
        "w",
        newline=""
    )


    csv_writer = csv.writer(
        csv_file
    )


    csv_writer.writerow(
        [
            "frame",
            "time_seconds",
            "smoothed_fps",
            "current_objects",
            "unique_tracks",
            "class_counts"
        ]
    )


    # --------------------------------------------------------
    # TRACKING VARIABLES
    # --------------------------------------------------------

    frame_number = 0


    unique_track_ids = set()


    fps_history = deque(
        maxlen=20
    )


    screenshot_count = 0


    print("\nControls:")

    print("Q = Quit")

    print("S = Save screenshot")


    # --------------------------------------------------------
    # PROCESS VIDEO
    # --------------------------------------------------------

    while True:


        success, frame = capture.read()


        if not success:

            break


        frame_number += 1


        start_time = time.time()


        # Detection and persistent tracking
        results = model.track(
            source=frame,
            conf=min(
                MODEL_CANDIDATE_CONFIDENCE,
                confidence
            ),
            iou=NMS_IOU_THRESHOLD,
            persist=True,
            verbose=False
        )


        result = results[0]


        annotated_frame = frame.copy()


        (
            annotated_frame,
            class_counts,
            total_objects,
            current_track_ids
        ) = draw_detections(

            annotated_frame,

            result,

            default_confidence=confidence,

            print_results=False,

            show_tracking_ids=True
        )


        # Update unique tracking IDs
        unique_track_ids.update(
            current_track_ids
        )


        # ----------------------------------------------------
        # FPS CALCULATION
        # ----------------------------------------------------

        elapsed = (
            time.time() - start_time
        )


        if elapsed > 0:

            instant_fps = (
                1.0 / elapsed
            )

        else:

            instant_fps = 0.0


        fps_history.append(
            instant_fps
        )


        smoothed_fps = (
            sum(fps_history)
            / len(fps_history)
        )


        # ----------------------------------------------------
        # DASHBOARD
        # ----------------------------------------------------

        annotated_frame = draw_dashboard(

            annotated_frame,

            smoothed_fps,

            total_objects,

            class_counts,

            unique_objects=len(
                unique_track_ids
            )
        )


        # ----------------------------------------------------
        # CSV ANALYTICS
        # ----------------------------------------------------

        if is_webcam:

            video_time = (
                time.time()
            )

        else:

            video_time = (
                frame_number
                / input_fps
            )


        csv_writer.writerow(
            [
                frame_number,

                round(
                    video_time,
                    2
                ),

                round(
                    smoothed_fps,
                    2
                ),

                total_objects,

                len(
                    unique_track_ids
                ),

                dict(
                    class_counts
                )
            ]
        )


        # ----------------------------------------------------
        # SAVE VIDEO
        # ----------------------------------------------------

        if writer is not None:

            writer.write(
                annotated_frame
            )


        # ----------------------------------------------------
        # DISPLAY
        # ----------------------------------------------------

        display_frame = resize_for_display(
            annotated_frame
        )


        cv2.imshow(
            "SmartVision AI - Q Quit | S Screenshot",
            display_frame
        )


        key = (
            cv2.waitKey(1)
            & 0xFF
        )


        # Quit
        if key == ord("q"):

            break


        # Screenshot
        elif key == ord("s"):

            screenshot_count += 1


            screenshot_path = os.path.join(

                SCREENSHOT_FOLDER,

                f"{source_name}_"
                f"screenshot_"
                f"{screenshot_count:03d}.jpg"
            )


            cv2.imwrite(
                screenshot_path,
                annotated_frame
            )


            print(
                "Screenshot saved:",
                screenshot_path
            )


    # --------------------------------------------------------
    # CLEANUP
    # --------------------------------------------------------

    capture.release()


    if writer is not None:

        writer.release()


    csv_file.close()


    cv2.destroyAllWindows()


    print("\n" + "=" * 65)

    print(
        "TRACKING FINISHED"
    )


    print(
        "Frames processed:",
        frame_number
    )


    print(
        "Unique tracking IDs:",
        len(unique_track_ids)
    )


    if save_output:

        print(
            "Video saved:",
            output_path
        )


    print(
        "Analytics saved:",
        csv_path
    )


    print("=" * 65)


# ============================================================
# 12. BATCH VIDEO FOLDER MODE
# ============================================================

def detect_video_folder(
    folder_path,
    confidence=0.45
):


    if not os.path.isdir(
        folder_path
    ):

        print(
            "Video folder not found:",
            folder_path
        )

        return


    video_files = sorted(
        [
            filename

            for filename
            in os.listdir(folder_path)

            if filename.lower().endswith(
                VIDEO_EXTENSIONS
            )
        ]
    )


    if not video_files:

        print(
            "No supported videos found in:",
            folder_path
        )

        return


    print(
        f"\nFound {len(video_files)} video(s)."
    )


    for index, filename in enumerate(
        video_files,
        start=1
    ):


        print(
            f"\nVIDEO "
            f"{index}/{len(video_files)}: "
            f"{filename}"
        )


        video_path = os.path.join(
            folder_path,
            filename
        )


        detect_video(
            source=video_path,
            confidence=confidence,
            save_output=True
        )


# ============================================================
# 13. COMMAND LINE MENU
# ============================================================

def main():


    parser = argparse.ArgumentParser(

        description=(
            "SmartVision AI - Detection, "
            "Batch Processing, Tracking "
            "and Analytics"
        )
    )


    parser.add_argument(

        "--mode",

        choices=[
            "image",
            "folder",
            "video",
            "video-folder",
            "webcam"
        ],

        required=True,

        help=(
            "image | folder | video | "
            "video-folder | webcam"
        )
    )


    parser.add_argument(

        "--source",

        default=None,

        help=(
            "Image path, video path, "
            "or folder path"
        )
    )


    parser.add_argument(

        "--confidence",

        type=float,

        default=0.45,

        help=(
            "Detection confidence threshold"
        )
    )


    args = parser.parse_args()


    # --------------------------------------------------------
    # IMAGE MODE
    # --------------------------------------------------------

    if args.mode == "image":


        if args.source is None:

            print(
                "Provide an image using --source"
            )

            return


        detect_image(
            args.source,
            args.confidence
        )


    # --------------------------------------------------------
    # IMAGE FOLDER MODE
    # --------------------------------------------------------

    elif args.mode == "folder":


        folder_path = (
            args.source

            if args.source is not None

            else IMAGE_FOLDER
        )


        detect_folder(
            folder_path,
            args.confidence
        )


    # --------------------------------------------------------
    # VIDEO MODE
    # --------------------------------------------------------

    elif args.mode == "video":


        if args.source is None:

            print(
                "Provide a video using --source"
            )

            return


        detect_video(
            args.source,
            args.confidence,
            save_output=True
        )


    # --------------------------------------------------------
    # VIDEO FOLDER MODE
    # --------------------------------------------------------

    elif args.mode == "video-folder":


        folder_path = (
            args.source

            if args.source is not None

            else VIDEO_FOLDER
        )


        detect_video_folder(
            folder_path,
            args.confidence
        )


    # --------------------------------------------------------
    # WEBCAM MODE
    # --------------------------------------------------------

    elif args.mode == "webcam":


        detect_video(
            source=0,
            confidence=args.confidence,
            save_output=True
        )


# ============================================================
# 14. START PROGRAM
# ============================================================

if __name__ == "__main__":

    main()