# 🚀 SmartVision AI

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python\&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv\&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO-Ultralytics-111827)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy\&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20%7C%20macOS-success)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)
![Made%20With](https://img.shields.io/badge/Made%20With-Python-blue)

An AI-powered computer vision application built with **Python**, **OpenCV**, and **Ultralytics YOLO** for real-time object detection, object tracking, image processing, video analysis, webcam inference, and CSV analytics generation.

---

# 📌 Features

* 🎯 Real-time Object Detection
* 📷 Image Detection
* 🖼️ Batch Image Processing
* 🎥 Video Detection
* 📹 Live Webcam Detection
* 🚶 Object Tracking
* 📊 CSV Analytics Export
* 📸 Screenshot Capture
* 💾 Automatic Output Generation
* ⚡ Fast YOLO Inference

---

# 🛠️ Tech Stack

| Technology       | Purpose              |
| ---------------- | -------------------- |
| Python           | Programming Language |
| OpenCV           | Computer Vision      |
| Ultralytics YOLO | Object Detection     |
| NumPy            | Numerical Operations |

---

# 📁 Project Structure

```text
SmartVision-AI/
│
├── images/
├── videos/
├── outputs/
│   ├── analytics/
│   ├── images/
│   ├── screenshots/
│   └── videos/
│
├── smartvision_ai.py
├── requirements.txt
├── README.md
├── LICENSE
└── SmartVision_AI_Project_Explanation_Dennish_Yadav.pdf
```

---

# 🚀 Installation

### Clone the repository

```bash
git clone https://github.com/your-username/SmartVision-AI.git
cd SmartVision-AI
```

### Create a Virtual Environment

**Windows**

```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/macOS**

```bash
python3 -m venv venv
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 📦 Required Packages

```text
opencv-python
ultralytics
numpy
```

---

# 🤖 YOLO Model

Download the required YOLO model and place it inside the project root.

```
yolo26n.pt
```

> **Note:** Model weights are not included in this repository to keep it lightweight.

---

# ▶️ Usage

Run the application using:

```bash
python smartvision_ai.py --mode webcam --confidence 0.45
python smartvision_ai.py --mode video --source videos/Test.MP4 --confidence 0.45
python smartvision_ai.py --mode folder --source images --confidence 0.45 

```

---

# 📊 Output

The application automatically generates processed files inside:

```text
outputs/
```

Including:

* Annotated Images
* Processed Videos
* Webcam Screenshots
* Detection Analytics (CSV)

---

# 📈 Analytics

CSV reports are generated automatically after processing.

Example files:

```text
image_batch_summary.csv
test_analytics.csv
webcam_analytics.csv
```

---

# 📸 Screenshots

### 🐾 Animal Detection

![Animal Detection](screenshots/Animal%20Detection.png)

---

### 🎮 Game Detection

![Game Detection](screenshots/Game%20Detection.png)

---

### 🎥 Video Detection

![Video Detection](screenshots/Video%20Detection.jpg)

---

### 📹 Webcam Detection

![Webcam Detection](screenshots/Webcam_Detection.jpg)

---

# 🔮 Future Improvements

* Face Recognition
* License Plate Recognition
* Pose Estimation
* Custom YOLO Model Training
* Streamlit Web Application
* REST API Integration
* Cloud Deployment
* Performance Dashboard

---

# 🤝 Contributing

Contributions are welcome!

1. Fork the repository.
2. Create a new feature branch.
3. Commit your changes.
4. Push the branch.
5. Open a Pull Request.

---

# 📄 License

This project is licensed under the **MIT License**.

---

# 👨‍💻 Author

**Dennish Yadav**

* GitHub: https://github.com/dennish-8055


---

## ⭐ Support

If you found this project useful, please consider giving it a **⭐ Star** on GitHub.

It helps others discover the project and motivates further development.
