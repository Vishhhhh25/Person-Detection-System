# 🚶 AI-Powered People Detection & Analytics System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

**Real-time pedestrian detection and tracking system using YOLOv8 with comprehensive analytics**

[Features](#-features) • [Demo](#-demo) • [Installation](#-installation) • [Usage](#-usage) • [How It Works](#-how-it-works) • [Contributing](#-contributing)

</div>

---

## 📋 Overview

This project is an **intelligent people detection and analytics system** built with YOLOv8n and Streamlit. It processes video footage to detect, track, and analyze pedestrian movement in real-time, making it perfect for traffic analysis, crowd monitoring, and urban planning applications.

### ✨ Key Highlights

- 🎯 **Accurate Detection**: Advanced filtering eliminates false positives (signs, objects)
- 📊 **Real-time Tracking**: Multi-object tracking with unique ID assignment
- 📈 **Rich Analytics**: Comprehensive statistics and visualizations
- 🎬 **Video Processing**: Upload and process videos with annotated output
- 💾 **Data Export**: Download processed videos and CSV logs
- 🚀 **User-Friendly**: Clean Streamlit interface for easy interaction

---

## 🎯 Features

### Detection & Tracking
- ✅ YOLOv8n-powered person detection
- ✅ Advanced filtering (aspect ratio, height, position-based)
- ✅ Individual tracking with unique IDs
- ✅ Clean bounding boxes without trails
- ✅ High confidence threshold (60%+)

### Analytics Dashboard
- 📊 Real-time people count
- 📈 Cumulative crossing statistics
- ⏱️ Average time in frame analysis
- 📉 Time distribution histograms
- 🎨 Interactive Plotly visualizations

### Output & Export
- 🎥 Annotated video with bounding boxes and IDs
- 📋 Detailed frame-by-frame logs
- 💾 Downloadable CSV reports
- 📊 Summary statistics table

---

## 🎬 Demo

### Input vs Output

| Original Frame | Processed Frame |
|:--------------:|:---------------:|
| Raw video feed | Detected people with tracking IDs |

### Sample Statistics

```
Total People Crossed: 143
Average Time in Frame: 4.52 seconds
Max People at Once: 21
```

---

## 🛠️ Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Git

### Step 1: Clone the Repository

```bash
git clone https://github.com/Vishhhhh25/Person-Detection-System.git
cd Person-Detection-System
```

### Step 2: Create Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Download YOLOv8 Model

The YOLOv8n model will be automatically downloaded on first run, or you can download it manually:

```bash
# The model will be downloaded automatically when you run the app
# Or download manually:
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt
```

---

## 🚀 Usage

### Running the Application

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`

### Step-by-Step Guide

1. **Upload Video**
   - Click "Browse files" in the sidebar
   - Select a video file (MP4, AVI, or MOV)
   - Supported formats: `.mp4`, `.avi`, `.mov`

2. **Process Video**
   - Click the "🎬 Start Processing" button
   - Wait for the processing to complete
   - Progress bar shows real-time status

3. **View Results**
   - **Output Video**: Watch the annotated video with detections
   - **Summary**: View key statistics and metrics
   - **Detailed Logs**: Explore frame-by-frame data
   - **Analytics**: Interactive charts and visualizations

4. **Download Results**
   - Download annotated video (MP4)
   - Export logs as CSV
   - Save for further analysis

---

## 🧠 How It Works

### Architecture

```
Video Input → YOLOv8 Detection → Filtering → Tracking → Analytics → Output
```

### Detection Pipeline

1. **Frame Extraction**: Video is split into individual frames
2. **YOLO Detection**: YOLOv8n detects people in each frame
3. **Filtering**: Advanced filters remove false positives:
   - Aspect ratio check (1.2-5.0 for standing people)
   - Height-based filtering (15%-80% of frame height)
   - Position filtering (exclude top 10% of frame)
   - Confidence threshold (60%+)
4. **Tracking**: Custom algorithm assigns unique IDs and tracks movement
5. **Analytics**: Statistics calculated and visualizations generated

### Tracking Algorithm

```python
- Distance-based matching (max 50 pixels)
- Track persistence (2 second timeout)
- Entry/exit time logging
- Trajectory analysis
```

### Key Parameters

| Parameter | Value | Purpose |
|-----------|-------|---------|
| Confidence Threshold | 0.6 | Minimum detection confidence |
| Max Distance | 50px | Maximum tracking distance |
| Track Timeout | 2.0s | Time before track removal |
| Min Height | 15% frame | Minimum person height |
| Aspect Ratio | 1.2-5.0 | Width to height ratio |

---

## 📊 Technologies Used

### Core Technologies
- **Python 3.8+**: Programming language
- **Streamlit**: Web application framework
- **YOLOv8n**: Object detection model
- **OpenCV**: Video processing
- **NumPy**: Numerical computations

### Visualization & Data
- **Plotly**: Interactive charts
- **Pandas**: Data manipulation
- **Matplotlib**: Additional plotting

### Deep Learning
- **Ultralytics**: YOLO implementation
- **PyTorch**: Backend framework

---

## 📁 Project Structure

```
Person-Detection-System/
│
├── app.py                  # Main Streamlit application
├── requirements.txt        # Python dependencies
├── README.md              # Project documentation
├── .gitignore             # Git ignore file
│
├── models/                # Model files (auto-downloaded)
│   └── yolov8n.pt
│
├── sample_videos/         # Sample test videos
│   └── test_video.mp4
│
└── outputs/               # Processed outputs (temporary)
    ├── annotated_videos/
    └── logs/
```

---

## 📦 Requirements

```txt
streamlit>=1.28.0
opencv-python>=4.8.0
numpy>=1.24.0
pandas>=2.0.0
ultralytics>=8.0.0
plotly>=5.17.0
torch>=2.0.0
```

---

## 🎨 Features in Detail

### 1. Smart Detection Filtering

**Problem**: Original system detected traffic signs and left annotation trails

**Solution**: 
- Aspect ratio validation (people are taller than wide)
- Height-based filtering (eliminate very small/large objects)
- Position-based filtering (ignore top of frame)
- Increased confidence threshold

### 2. Clean Annotation

**Before**: Annotations left trails across frames

**After**: Each frame is rendered fresh with current detections only

### 3. Comprehensive Analytics

- **Time-series Analysis**: Track people count over time
- **Distribution Charts**: Analyze dwell time patterns
- **Statistical Summary**: Key metrics at a glance
- **Export Capability**: Download all data for external analysis

---

## 🔧 Configuration

### Adjusting Detection Parameters

Edit these values in `app.py` for different scenarios:

```python
# Detection confidence
conf=0.6  # Increase for fewer false positives

# Tracking distance
self.max_distance = 50  # Adjust for camera angle

# Height filters
self.min_height = frame_height * 0.15  # Minimum person height
self.max_height = frame_height * 0.8   # Maximum person height

# Aspect ratio
aspect_ratio = height / width
# Valid range: 1.2 to 5.0
```

---

## 📈 Use Cases

### Urban Planning
- Pedestrian flow analysis
- Crosswalk usage patterns
- Peak hour identification

### Traffic Management
- Intersection monitoring
- Jaywalking detection
- Crowd density tracking

### Retail Analytics
- Foot traffic measurement
- Customer dwell time
- Store entrance monitoring

### Security & Safety
- Crowd monitoring
- Restricted area surveillance
- Emergency evacuation analysis

---

## 🤝 Contributing

Contributions are welcome! Here's how you can help:

1. **Fork the repository**
2. **Create a feature branch**
   ```bash
   git checkout -b feature/AmazingFeature
   ```
3. **Commit your changes**
   ```bash
   git commit -m 'Add some AmazingFeature'
   ```
4. **Push to the branch**
   ```bash
   git push origin feature/AmazingFeature
   ```
5. **Open a Pull Request**

### Ideas for Contribution
- 🎯 Add heatmap visualization
- 📊 Implement direction detection
- 🔄 Add real-time camera feed support
- 🌐 Multi-language support
- 📱 Mobile-responsive UI improvements

---

## 🐛 Known Issues & Limitations

- ⚠️ Processing time depends on video length and resolution
- ⚠️ Best performance with stationary camera footage
- ⚠️ May struggle with heavily occluded subjects
- ⚠️ Requires adequate lighting conditions

---

## 🔮 Future Enhancements

- [ ] Real-time webcam support
- [ ] Direction detection (entry vs exit)
- [ ] Heatmap generation
- [ ] Multi-camera synchronization
- [ ] Age/gender classification
- [ ] Cloud deployment
- [ ] Mobile app version
- [ ] API endpoint for integration

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Vishakha Waghmare**

- GitHub: [@Vishhhhh25](https://github.com/Vishhhhh25)
- LinkedIn: [Your LinkedIn Profile](#)

---

## 🙏 Acknowledgments

- [Ultralytics](https://github.com/ultralytics/ultralytics) for YOLOv8
- [Streamlit](https://streamlit.io/) for the amazing framework
- [OpenCV](https://opencv.org/) for computer vision tools
- Community contributors and testers

---

## 📞 Support

If you encounter any issues or have questions:

1. Check the [Issues](https://github.com/Vishhhhh25/Person-Detection-System/issues) page
2. Create a new issue with detailed description
3. Contact via [email](mailto:your.email@example.com)

---

## ⭐ Star History

If you find this project useful, please consider giving it a star! ⭐

[![Star History Chart](https://api.star-history.com/svg?repos=Vishhhhh25/Person-Detection-System&type=Date)](https://star-history.com/#Vishhhhh25/Person-Detection-System&Date)

---

<div align="center">

**Made with ❤️ and Python**

[⬆ Back to Top](#-ai-powered-people-detection--analytics-system)

</div>
