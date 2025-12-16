# Robot Arm Intelligent Control System

A four-axis robotic arm control system based on PyQt5 and OpenCV, integrating kinematics calculation, trajectory planning, and visual monitoring features.

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyQt5](https://img.shields.io/badge/PyQt5-5.15+-green.svg)](https://pypi.org/project/PyQt5/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.5+-red.svg)](https://opencv.org/)

## Features

### Real-time Control
- **Four-axis Servo Motor Control**: Real-time slider control (range 20-160°)
- **Bidirectional Synchronization**: Physical robot arm moves synchronously when adjusting sliders
- **Serial Communication**: 115200 baud, automatic COM port detection

### Kinematics System
- **DH Parameter Modeling**: 5-joint DH parameter table (4 controllable + 1 end-effector correction)
- **Forward Kinematics**: Real-time calculation of end-effector position (x, y, z)
- **Inverse Kinematics**: Hybrid grid search + gradient descent algorithm
  - Initial grid: 30° interval coarse search
  - Fine optimization: 2° step gradient descent
  - Accuracy: < 5mm error, 100% success rate

### Trajectory Planning
- **Waypoint Recording**: Record multiple target positions
- **Automatic Path Planning**: Linear interpolation to generate smooth trajectories
- **Trajectory Execution**: 500ms interval automatic execution, pause/stop supported
- **Trajectory Management**: Save/load JSON format trajectory files

### 3D Visualization
- **Real-time 3D Display**: matplotlib 3D animation showing arm pose
- **Coordinate Axis Display**: Show each joint coordinate system and DH parameters
- **Dynamic Update**: Real-time 3D model update with control

### Visual Monitoring
- **Camera Integration**: Real-time monitoring of robot arm movement
- **Red Point Tracking**: HSV color space detection for red stickers
- **Adjustable Parameters**: 6 sliders to adjust HSV thresholds
- **Position Display**: Mark detected point coordinates and quantity

## Quick Start

### Installation Requirements

```bash
pip install -r requirements.txt
```

**Main Dependencies:**
- PyQt5 >= 5.15
- numpy >= 1.19
- matplotlib >= 3.3
- pyserial >= 3.5
- opencv-python >= 4.5

### Launch Program

**Method 1: Using Batch File (Recommended)**
```bash
start_controller.bat
```

**Method 2: Direct Execution**
```bash
python integrated_controller.py
```

### Arduino Setup

1. Upload `robot_arm_with_opencv.ino` to Arduino
2. Confirm using PCA9685 I2C servo driver board
3. Hardware connections:
   - SDA → Arduino SDA
   - SCL → Arduino SCL
   - 4 servo motors connected to PCA9685

## User Guide

### 1. Kinematics Control Tab

**Real-time Control Mode**
- Drag sliders to adjust each axis angle (20-160°)
- Physical arm moves synchronously
- Observe DH parameters and end-effector position changes

**Waypoint Recording and Trajectory Planning**
1. Adjust the arm to target position
2. Click "Record Current Position"
3. Repeat steps 1-2 to record multiple waypoints
4. Click "Plan Path" to generate trajectory
5. Observe the path in 3D visualization

### 2. Trajectory Execution Tab

**Execute Trajectory**
1. From Kinematics tab, click "Load to Execution"
2. Or use "Open File" to load JSON trajectory
3. Click "Start Execution"
4. Use pause/stop/continue to control execution

**Trajectory Format (JSON)**
```json
{
  "waypoints": [
    {"theta1": 90, "theta2": 90, "theta3": 90, "theta4": 90},
    {"theta1": 45, "theta2": 60, "theta3": 120, "theta4": 90}
  ]
}
```

### 3. Visual Monitoring Tab

**Start Visual Monitoring**
1. Select camera ID (default 0)
2. Click "Open Camera"
3. Adjust HSV thresholds for precise red point detection
   - H lower: 0, upper: 10 (red hue)
   - S lower: 100, upper: 255 (saturation)
   - V lower: 100, upper: 255 (brightness)

**Red Point Sticker Recommendations**
- Place red circular stickers at joint positions
- Avoid red interference in the background
- Adjust lighting appropriately to improve detection accuracy

## Kinematics Parameters

### DH Parameter Table (5 Joints)

| Joint | θ (deg) | d (mm) | a (mm) | α (deg) | Description |
|-------|---------|--------|--------|---------|-------------|
| 1 | θ₁ | 77 | 0 | 90 | Base rotation (Servo 1) |
| 2 | θ₂ + 90 | 0 | 105 | 0 | Upper arm pitch (Servo 2, reversed) |
| 3 | θ₃ | 0 | 98 | 0 | Forearm pitch (Servo 3) |
| 4 | θ₄ | 0 | 76 | 0 | End-effector pitch (Servo 4, reversed) |
| 5 | -90 | 163 | 0 | 0 | End-effector correction |

**Note:** Axes 2 and 4 have direction reversal mapping

### Servo Motor Limits
- **Angle Range**: 20° - 160°
- **Initial Position**: 90° (neutral position)
- **Control Precision**: 1°
- **Movement Speed**: Approximately 0.1 sec/60°

## Project Structure

```
robot_arm_with_opencv/
├── integrated_controller.py    # Main control program (PyQt5 interface)
├── kinematics_control.py       # Kinematics calculation module
├── robot_arm_with_opencv.ino   # Arduino firmware
├── requirements.txt            # Python dependencies
├── start_controller.bat        # Startup script
├── README.md                   # This document
├── docs/                       # Documentation folder
│   └── KINEMATICS_README.md   # Detailed kinematics documentation
├── tests/                      # Tests and debugging tools
│   ├── test_kinematics.py     # Kinematics tests
│   ├── test_simple_ik.py      # Inverse kinematics tests
│   ├── analyze_kinematics.py  # Kinematics analysis
│   ├── debug_fk.py            # Forward kinematics debugging
│   ├── 01.json                # Test trajectory 1
│   └── test.json              # Test trajectory 2
└── legacy/                     # Legacy code
    └── robot_arm_controller.py # First version controller
```

## Arduino Communication Protocol

### Command Format
```
angle1,angle2,angle3,angle4\n
```

### Example
```
90,45,120,60\n
```
Meaning: Servo 1 → 90°, Servo 2 → 45°, Servo 3 → 120°, Servo 4 → 60°

### Arduino Response
```
OK: Motor angles set
```

## Troubleshooting

### Problem: Cannot Connect to Arduino
- Check if COM port is correct
- Confirm Arduino firmware is uploaded
- Check USB cable connection

### Problem: Inverse Kinematics Failed
- Target position may be outside workspace
- Check DH parameter settings
- View error messages in log records

### Problem: Visual Monitoring Cannot Detect Red Points
- Adjust HSV threshold parameters
- Improve lighting environment
- Use brighter red stickers
- Remove red interference from background

### Problem: Arm Moves in Wrong Direction
- Axes 2 and 4 direction reversal is already implemented in the program
- If adjustment is needed, modify the `get_dh_params()` function

## Changelog

### v2.0 (2025-12-01)
- Integrated visual monitoring feature (OpenCV)
- Added red point tracking and HSV parameter adjustment
- Improved trajectory execution system (500ms interval)
- Fixed inverse kinematics algorithm (grid search + gradient descent)
- Fixed axes 2 and 4 direction mapping issues
- Improved 3D animation performance and stability

### v1.0
- Basic Serial control
- PyQt5 graphical interface
- DH parameter kinematics system
- Trajectory planning and recording features

## License

This project is for educational and research purposes.

## Developer

Created in 2025, developed using Python + PyQt5 + OpenCV.

---

**Important Notes:**
1. First Arduino connection requires 2 seconds for initialization
2. Program automatically disconnects Serial connection and camera when closing
3. Recommended to use visual monitoring feature under good lighting conditions
4. Ensure no obstacles around the arm before executing trajectory
