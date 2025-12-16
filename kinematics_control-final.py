#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Robot Arm Kinematics Control System
Includes forward kinematics, inverse kinematics, path planning, and 3D animation simulation
Note: X and Y axes are swapped from standard DH convention
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation
from matplotlib.widgets import Slider, Button
import json
import time
from PyQt5.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, QHBoxLayout,
                             QWidget, QLabel, QSlider, QPushButton, QComboBox,
                             QGroupBox, QTableWidget, QTableWidgetItem, QSpinBox,
                             QDoubleSpinBox, QTextEdit, QTabWidget, QGridLayout,
                             QMessageBox, QFileDialog, QCheckBox)
from PyQt5.QtCore import Qt, pyqtSignal, QTimer
from PyQt5.QtGui import QFont
import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

class DHParameters:
    """DH Parameters Class - Can be modified"""
    def __init__(self):
        # DH parameter table [theta, d, a, alpha] (units: degrees, mm, mm, degrees)
        # Modify these values according to your actual robot arm specifications
        self.dh_table = np.array([
            [0,    30,   0,   -90],     # Joint 1: Base rotation
            [-90,  0,    160,   0],     # Joint 2: Upper arm
            [90,   0,    140,   0],     # Joint 3: Forearm
            [90,   0,    120,    0],     # Joint 4: Gripper axis
            [-90,  0,     55,    0]       # End-effector correction, cannot rotate, only represents end position
        ])

        # Joint limits [min, max] (degrees) - Based on hardware limits
        # self.joint_limits = np.array([
        #     [20, 160],    # Joint 1: Base rotation (20-160 degrees)
        #     [20, 160],    # Joint 2: Upper arm (20-160 degrees)
        #     [20, 160],    # Joint 3: Forearm (20-160 degrees)
        #     [20, 160]     # Joint 4: Gripper (20-160 degrees)
        # ])

        self.joint_limits = np.array([
            [-180, 180],    # Joint 1: Base rotation (20-160 degrees)
            [-180, 180],    # Joint 2: Upper arm (20-160 degrees)
            [-180, 180],    # Joint 3: Forearm (20-160 degrees)
            [-180, 180]     # Joint 4: Gripper (20-160 degrees)
        ])
        

    def get_dh_params(self, joint_angles):
        """Get DH parameters for current joint angles"""
        dh_current = self.dh_table.copy()
        # joint_angles are servo motor absolute angles, need to convert to DH parameter offsets
        if len(joint_angles) == 4:
            for i in range(4):
                # DH theta = initial theta + (servo angle - initial servo angle)
                servo_offset = joint_angles[i] - 90  # 90 is servo motor initial position

                # Axis 2 (upper arm) and axis 4 (gripper) need reverse mapping
                if i == 1 or i == 3:  # Axis 2 and axis 4
                    servo_offset = -servo_offset

                dh_current[i, 0] = self.dh_table[i, 0] + servo_offset
        return dh_current

    def deg_to_rad(self, angles):
        """Convert degrees to radians"""
        return np.deg2rad(angles)

    def rad_to_deg(self, angles):
        """Convert radians to degrees"""
        return np.rad2deg(angles)

class ForwardKinematics:
    """Forward Kinematics Class"""
    def __init__(self, dh_params):
        self.dh_params = dh_params

    def dh_transform_matrix(self, theta, d, a, alpha):
        """Calculate single DH transformation matrix"""
        theta = np.deg2rad(theta)
        alpha = np.deg2rad(alpha)

        ct = np.cos(theta)
        st = np.sin(theta)
        ca = np.cos(alpha)
        sa = np.sin(alpha)

        T = np.array([
            [ct,    -st*ca,    st*sa,     a*ct],
            [st,    ct*ca,     -ct*sa,    a*st],
            [0,     sa,        ca,        d],
            [0,     0,         0,         1]
        ])
        return T

    def swap_xy(self, position):
        """Swap X and Y coordinates"""
        return np.array([position[1], position[0], position[2]])

    def forward_kinematics(self, joint_angles):
        """Calculate forward kinematics with X-Y swapped"""
        dh_current = self.dh_params.get_dh_params(joint_angles)

        # Initial transformation matrix
        T_total = np.eye(4)
        transforms = [T_total.copy()]

        # Calculate transformation for each joint
        for i in range(len(dh_current)):
            theta, d, a, alpha = dh_current[i]
            T_i = self.dh_transform_matrix(theta, d, a, alpha)
            T_total = T_total @ T_i
            transforms.append(T_total.copy())

        # Extract end-effector position and orientation
        # Swap X and Y axes
        raw_position = T_total[:3, 3]
        end_position = self.swap_xy(raw_position)
        end_orientation = T_total[:3, :3]

        return end_position, end_orientation, transforms

    def get_end_effector_pitch(self, joint_angles):
        """Calculate end-effector pitch angle (angle with horizontal plane) in degrees"""
        _, orientation, _ = self.forward_kinematics(joint_angles)
        # The Z component of the end-effector's X-axis gives us the pitch
        z_component = orientation[2, 0]
        x_component = orientation[0, 0]
        y_component = orientation[1, 0]
        horizontal_length = np.sqrt(x_component**2 + y_component**2)
        pitch_rad = np.arctan2(z_component, horizontal_length)
        return np.rad2deg(pitch_rad)

    def forward_kinematics_with_pitch(self, joint_angles):
        """Calculate forward kinematics returning position and pitch"""
        end_position, _, _ = self.forward_kinematics(joint_angles)
        pitch = self.get_end_effector_pitch(joint_angles)
        return np.array([end_position[0], end_position[1], end_position[2], pitch])

    def get_all_joint_positions(self, joint_angles):
        """Get positions of all joints with X-Y swapped"""
        _, _, transforms = self.forward_kinematics(joint_angles)
        positions = []

        for T in transforms:
            raw_pos = T[:3, 3]
            # Swap X and Y for each joint position
            swapped_pos = self.swap_xy(raw_pos)
            positions.append(swapped_pos)

        return np.array(positions)

class InverseKinematics:
    """Inverse Kinematics Class"""
    def __init__(self, dh_params, forward_kin):
        self.dh_params = dh_params
        self.forward_kin = forward_kin

    def jacobian(self, joint_angles, include_pitch=True):
        """Calculate Jacobian matrix - Only consider first 4 controllable joints
        Returns 4x4 matrix if include_pitch=True (x, y, z, pitch), else 3x4 (x, y, z)
        """
        epsilon = 1.0  # Use larger variation (1 degree)
        # Ensure only 4 joint angles are used
        joint_angles = joint_angles[:4] if len(joint_angles) > 4 else joint_angles

        rows = 4 if include_pitch else 3
        jacobian = np.zeros((rows, len(joint_angles)))

        # Current end-effector state (position + pitch)
        if include_pitch:
            current_state = self.forward_kin.forward_kinematics_with_pitch(joint_angles)
        else:
            current_state, _, _ = self.forward_kin.forward_kinematics(joint_angles)

        for i in range(len(joint_angles)):
            # Forward small variation
            angles_plus = joint_angles.copy()
            angles_plus[i] += epsilon
            angles_plus[i] = np.clip(angles_plus[i], -180, 180)

            # Backward small variation
            angles_minus = joint_angles.copy()
            angles_minus[i] -= epsilon
            angles_minus[i] = np.clip(angles_minus[i], -180, 180)

            # Calculate state change (central difference)
            if include_pitch:
                state_plus = self.forward_kin.forward_kinematics_with_pitch(angles_plus)
                state_minus = self.forward_kin.forward_kinematics_with_pitch(angles_minus)
            else:
                state_plus, _, _ = self.forward_kin.forward_kinematics(angles_plus)
                state_minus, _, _ = self.forward_kin.forward_kinematics(angles_minus)

            # Actual angle change
            actual_delta = angles_plus[i] - angles_minus[i]

            # Calculate partial derivative (state change / angle change)
            if actual_delta > 0:
                jacobian[:, i] = (state_plus - state_minus) / actual_delta
            else:
                # If cannot calculate, use one-sided difference
                jacobian[:, i] = (state_plus - current_state) / epsilon

        return jacobian

    def inverse_kinematics_iterative(self, target, initial_angles=None, max_iterations=100, tolerance=5.0, pitch_tolerance=5.0):
        """Use improved numerical method to solve inverse kinematics
        Args:
            target: [X, Y, Z, pitch] where pitch is end-effector angle with horizontal (degrees)
                   or [X, Y, Z] for position-only IK (backward compatible)
            initial_angles: Starting joint angles
            max_iterations: Maximum iterations for optimization
            tolerance: Position error tolerance in mm
            pitch_tolerance: Pitch angle error tolerance in degrees
        """
        # Handle both 3D (position only) and 4D (position + pitch) targets
        if len(target) == 3:
            target_position = np.array(target)
            target_pitch = None
            include_pitch = False
        else:
            target_position = np.array(target[:3])
            target_pitch = target[3]
            include_pitch = True

        print(f"[IK] Target: pos={target_position}, pitch={target_pitch}°")

        # target_position is in swapped coordinates
        # To calculate base rotation, we need to swap back: physical_x = target_y, physical_y = target_x
        x_swapped, y_swapped, z = target_position
        physical_x = y_swapped  # Swap back for calculation
        physical_y = x_swapped  # Swap back for calculation

        # First joint (base) can be calculated directly using physical coordinates
        theta1_rad = np.arctan2(physical_y, physical_x)
        servo1 = np.rad2deg(theta1_rad) + 90  # Convert to servo angle
        servo1 = np.clip(servo1, -180, 180)

        # For joints 2, 3, 4, use grid search to find best combination
        best_angles = None
        best_error = float('inf')

        # Coarse search
        for s2 in range(-150, 151, 30):
            for s3 in range(-150, 151, 30):
                for s4 in range(-120, 121, 30):
                    test_angles = [servo1, s2, s3, s4]
                    test_pos, _, _ = self.forward_kin.forward_kinematics(test_angles)
                    pos_error = np.linalg.norm(test_pos - target_position)

                    if include_pitch:
                        test_pitch = self.forward_kin.get_end_effector_pitch(test_angles)
                        pitch_error = abs(test_pitch - target_pitch)
                        # Combined error: position + weighted pitch
                        error = pos_error + pitch_error * 2.0  # Weight pitch error
                    else:
                        error = pos_error

                    if error < best_error:
                        best_error = error
                        best_angles = test_angles.copy()

        if best_angles is None:
            print(f"[IK] Grid search failed")
            return np.array([90, 90, 90, 90]), False, 0

        # Fine search: Optimize in small range around best point
        current_angles = np.array(best_angles, dtype=float)

        for iteration in range(max_iterations):
            current_pos, _, _ = self.forward_kin.forward_kinematics(current_angles)
            pos_error = np.linalg.norm(current_pos - target_position)

            if include_pitch:
                current_pitch = self.forward_kin.get_end_effector_pitch(current_angles)
                pitch_error = abs(current_pitch - target_pitch)
                error = pos_error + pitch_error * 2.0
            else:
                pitch_error = 0
                error = pos_error

            # Check convergence
            if pos_error < tolerance and (not include_pitch or pitch_error < pitch_tolerance):
                print(f"[IK] Success! Pos error: {pos_error:.1f}mm, Pitch error: {pitch_error:.1f}°, Angles: {current_angles}")
                return current_angles, True, iteration

            # Simple gradient descent
            step_size = 2.0  # 2 degrees per step
            improved = False

            for i in [1, 2, 3]:  # Only optimize joints 2, 3, 4
                # Try increase
                test_angles = current_angles.copy()
                test_angles[i] = np.clip(test_angles[i] + step_size, -180, 180)
                test_pos, _, _ = self.forward_kin.forward_kinematics(test_angles)
                pos_err_plus = np.linalg.norm(test_pos - target_position)
                if include_pitch:
                    pitch_plus = self.forward_kin.get_end_effector_pitch(test_angles)
                    error_plus = pos_err_plus + abs(pitch_plus - target_pitch) * 2.0
                else:
                    error_plus = pos_err_plus

                # Try decrease
                test_angles = current_angles.copy()
                test_angles[i] = np.clip(test_angles[i] - step_size, -180, 180)
                test_pos, _, _ = self.forward_kin.forward_kinematics(test_angles)
                pos_err_minus = np.linalg.norm(test_pos - target_position)
                if include_pitch:
                    pitch_minus = self.forward_kin.get_end_effector_pitch(test_angles)
                    error_minus = pos_err_minus + abs(pitch_minus - target_pitch) * 2.0
                else:
                    error_minus = pos_err_minus

                # Choose better direction
                if error_plus < error and error_plus < error_minus:
                    current_angles[i] = np.clip(current_angles[i] + step_size, -180, 180)
                    improved = True
                elif error_minus < error:
                    current_angles[i] = np.clip(current_angles[i] - step_size, -180, 180)
                    improved = True

            if not improved:
                # Reduce step size and retry
                step_size *= 0.5
                if step_size < 0.1:
                    break

        # Final check
        final_pos, _, _ = self.forward_kin.forward_kinematics(current_angles)
        final_pos_error = np.linalg.norm(final_pos - target_position)
        if include_pitch:
            final_pitch = self.forward_kin.get_end_effector_pitch(current_angles)
            final_pitch_error = abs(final_pitch - target_pitch)
            success = final_pos_error < tolerance * 2 and final_pitch_error < pitch_tolerance * 2
        else:
            final_pitch_error = 0
            success = final_pos_error < tolerance * 2

        print(f"[IK] Complete! Pos error: {final_pos_error:.1f}mm, Pitch error: {final_pitch_error:.1f}°, Angles: {current_angles}, Success: {success}")
        return current_angles, success, iteration

class PathPlanner:
    """Path Planning Class"""
    def __init__(self, forward_kin, inverse_kin):
        self.forward_kin = forward_kin
        self.inverse_kin = inverse_kin

    def interpolate_path(self, start_pos, end_pos, num_points=5):
        """Interpolate path points between two positions"""
        path_points = []
        for i in range(num_points):
            t = i / (num_points - 1)
            interpolated_pos = start_pos + t * (end_pos - start_pos)
            path_points.append(interpolated_pos)
        return np.array(path_points)

    def generate_trajectory(self, waypoints, current_angles=None):
        """Generate complete trajectory"""
        if len(waypoints) < 2:
            return [], []

        trajectory_points = []
        trajectory_angles = []

        # Starting angles (servo motor angles)
        if current_angles is None:
            current_angles = np.array([90, 90, 90, 90])

        for i in range(len(waypoints) - 1):
            start_pos = waypoints[i]
            end_pos = waypoints[i + 1]

            # Interpolate between two positions
            path_points = self.interpolate_path(start_pos, end_pos, num_points=4)

            for point in path_points:
                trajectory_points.append(point)

                # Calculate inverse kinematics
                angles, success, iterations = self.inverse_kin.inverse_kinematics_iterative(
                    point, initial_angles=current_angles
                )

                if success:
                    trajectory_angles.append(angles)
                    current_angles = angles  # Update current angles
                else:
                    print(f"Warning: Cannot reach point {point}, using previous step angles")
                    # Use previous step angles instead of initial angles
                    trajectory_angles.append(current_angles.copy())

        return trajectory_points, trajectory_angles

class RobotVisualizer:
    """Robot Arm 3D Visualization Class"""
    def __init__(self, forward_kin):
        self.forward_kin = forward_kin
        self.fig = plt.figure(figsize=(12, 8))
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.setup_plot()

    def setup_plot(self):
        """Setup plot environment"""
        self.ax.set_xlabel('X (mm)')
        self.ax.set_ylabel('Y (mm)')
        self.ax.set_zlabel('Z (mm)')
        self.ax.set_title('Robot Arm 3D Simulation')

        # Set axis limits
        limit = 400
        self.ax.set_xlim([-limit, limit])
        self.ax.set_ylim([-limit, limit])
        self.ax.set_zlim([0, limit])

    def draw_robot(self, joint_angles, waypoints=None, trajectory=None):
        """Draw robot arm"""
        self.ax.clear()
        self.setup_plot()

        # Get all joint positions (already X-Y swapped)
        positions = self.forward_kin.get_all_joint_positions(joint_angles)

        # Draw arm links
        self.ax.plot(positions[:, 0], positions[:, 1], positions[:, 2],
                    'b-o', linewidth=3, markersize=8, label='Robot Arm')

        # Draw joints
        for i, pos in enumerate(positions):
            self.ax.scatter(pos[0], pos[1], pos[2],
                          s=100, c='red' if i == len(positions)-1 else 'blue')
            joint_name = f'END' if i == len(positions)-1 else f'J{i}'
            self.ax.text(pos[0], pos[1], pos[2]+10, joint_name, fontsize=8)

        # Draw origin
        self.ax.scatter(0, 0, 0, s=200, c='green', marker='s', label='Base')

        # Draw waypoints
        if waypoints is not None and len(waypoints) > 0:
            waypoints = np.array(waypoints)
            self.ax.scatter(waypoints[:, 0], waypoints[:, 1], waypoints[:, 2],
                          s=100, c='yellow', marker='^', label='Target Points')

        # Draw trajectory
        if trajectory is not None and len(trajectory) > 0:
            trajectory = np.array(trajectory)
            self.ax.plot(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2],
                        'g--', linewidth=2, alpha=0.7, label='Planned Trajectory')

        self.ax.legend()
        self.fig.canvas.draw()

class KinematicsControlGUI(QMainWindow):
    """Kinematics Control Main Interface"""

    def __init__(self):
        super().__init__()
        self.dh_params = DHParameters()
        self.forward_kin = ForwardKinematics(self.dh_params)
        self.inverse_kin = InverseKinematics(self.dh_params, self.forward_kin)
        self.path_planner = PathPlanner(self.forward_kin, self.inverse_kin)

        # current_angles represents servo motor absolute angles (0-180 degrees)
        self.current_angles = np.array([90, 90, 90, 90])  # Servo motor initial position
        self.waypoints = []
        self.trajectory_points = []
        self.trajectory_angles = []

        self.init_ui()
        self.update_display()

    def init_ui(self):
        """Initialize UI"""
        self.setWindowTitle("Robot Arm Kinematics Control System v1.0")
        self.setGeometry(100, 100, 1400, 800)

        # Main widget
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)

        # Left control panel
        left_panel = self.create_control_panel()
        main_layout.addWidget(left_panel, 1)

        # Right 3D visualization
        right_panel = self.create_visualization_panel()
        main_layout.addWidget(right_panel, 2)

    def create_control_panel(self):
        """Create control panel"""
        panel = QWidget()
        layout = QVBoxLayout(panel)

        # Tab pages
        tabs = QTabWidget()

        # Joint control tab
        joint_tab = self.create_joint_control_tab()
        tabs.addTab(joint_tab, "Joint Control")

        # Waypoint recording tab
        waypoint_tab = self.create_waypoint_tab()
        tabs.addTab(waypoint_tab, "Waypoint Recording")

        # DH parameters tab
        dh_tab = self.create_dh_parameters_tab()
        tabs.addTab(dh_tab, "DH Parameters")

        # Path planning tab
        path_tab = self.create_path_planning_tab()
        tabs.addTab(path_tab, "Path Planning")

        layout.addWidget(tabs)
        return panel

    def create_joint_control_tab(self):
        """Create joint control tab"""
        tab = QWidget()
        layout = QVBoxLayout(tab)

        # Joint angle control
        joint_group = QGroupBox("Joint Angle Control")
        joint_layout = QGridLayout(joint_group)

        self.joint_sliders = []
        self.joint_spinboxes = []

        joint_names = ["Joint 1 (Base)", "Joint 2 (Upper Arm)", "Joint 3 (Forearm)", "Joint 4 (Gripper)"]

        for i, name in enumerate(joint_names):
            # Label
            joint_layout.addWidget(QLabel(name), i, 0)

            # Slider
            slider = QSlider(Qt.Horizontal)
            # Slider shows servo motor angle (20-160 degrees)
            slider.setMinimum(20)
            slider.setMaximum(160)
            slider.setValue(90)  # Servo motor initial position
            slider.valueChanged.connect(lambda v, idx=i: self.on_joint_changed(idx, v))
            self.joint_sliders.append(slider)
            joint_layout.addWidget(slider, i, 1)

            # Spinbox
            spinbox = QSpinBox()
            # Spinbox shows servo motor angle (20-160 degrees)
            spinbox.setMinimum(20)
            spinbox.setMaximum(160)
            spinbox.setValue(90)  # Servo motor initial position
            spinbox.setSuffix("°")
            spinbox.valueChanged.connect(lambda v, idx=i: self.on_joint_spinbox_changed(idx, v))
            self.joint_spinboxes.append(spinbox)
            joint_layout.addWidget(spinbox, i, 2)

        layout.addWidget(joint_group)

        # End-effector information
        ee_group = QGroupBox("End-Effector Position")
        ee_layout = QGridLayout(ee_group)

        ee_layout.addWidget(QLabel("X:"), 0, 0)
        self.ee_x_label = QLabel("0.0 mm")
        ee_layout.addWidget(self.ee_x_label, 0, 1)

        ee_layout.addWidget(QLabel("Y:"), 1, 0)
        self.ee_y_label = QLabel("0.0 mm")
        ee_layout.addWidget(self.ee_y_label, 1, 1)

        ee_layout.addWidget(QLabel("Z:"), 2, 0)
        self.ee_z_label = QLabel("0.0 mm")
        ee_layout.addWidget(self.ee_z_label, 2, 1)

        ee_layout.addWidget(QLabel("Pitch:"), 3, 0)
        self.ee_pitch_label = QLabel("0.0°")
        ee_layout.addWidget(self.ee_pitch_label, 3, 1)

        layout.addWidget(ee_group)

        return tab

    def create_waypoint_tab(self):
        """Create waypoint recording tab"""
        tab = QWidget()
        layout = QVBoxLayout(tab)

        # Current position recording
        current_group = QGroupBox("Current Position Recording")
        current_layout = QGridLayout(current_group)

        btn_record = QPushButton("Record Current Position")
        btn_record.clicked.connect(self.record_current_waypoint)
        current_layout.addWidget(btn_record, 0, 0, 1, 2)

        layout.addWidget(current_group)

        # Manual waypoint input
        manual_group = QGroupBox("Manual Waypoint Input")
        manual_layout = QGridLayout(manual_group)

        manual_layout.addWidget(QLabel("X:"), 0, 0)
        self.manual_x = QDoubleSpinBox()
        self.manual_x.setRange(-500, 500)
        self.manual_x.setSuffix(" mm")
        manual_layout.addWidget(self.manual_x, 0, 1)

        manual_layout.addWidget(QLabel("Y:"), 1, 0)
        self.manual_y = QDoubleSpinBox()
        self.manual_y.setRange(-500, 500)
        self.manual_y.setSuffix(" mm")
        manual_layout.addWidget(self.manual_y, 1, 1)

        manual_layout.addWidget(QLabel("Z:"), 2, 0)
        self.manual_z = QDoubleSpinBox()
        self.manual_z.setRange(0, 500)
        self.manual_z.setSuffix(" mm")
        manual_layout.addWidget(self.manual_z, 2, 1)

        manual_layout.addWidget(QLabel("Pitch:"), 3, 0)
        self.manual_pitch = QDoubleSpinBox()
        self.manual_pitch.setRange(-90, 90)
        self.manual_pitch.setSuffix("°")
        self.manual_pitch.setValue(0)
        manual_layout.addWidget(self.manual_pitch, 3, 1)

        btn_add_manual = QPushButton("Add Waypoint")
        btn_add_manual.clicked.connect(self.add_manual_waypoint)
        manual_layout.addWidget(btn_add_manual, 4, 0, 1, 2)

        layout.addWidget(manual_group)

        # Waypoint list
        waypoint_group = QGroupBox("Waypoint List")
        waypoint_layout = QVBoxLayout(waypoint_group)

        self.waypoint_table = QTableWidget(0, 5)
        self.waypoint_table.setHorizontalHeaderLabels(["#", "X (mm)", "Y (mm)", "Z (mm)", "Pitch (°)"])
        waypoint_layout.addWidget(self.waypoint_table)

        # List control buttons
        btn_layout = QHBoxLayout()

        btn_clear = QPushButton("Clear All")
        btn_clear.clicked.connect(self.clear_waypoints)
        btn_layout.addWidget(btn_clear)

        btn_delete = QPushButton("Delete Selected")
        btn_delete.clicked.connect(self.delete_selected_waypoint)
        btn_layout.addWidget(btn_delete)

        btn_save = QPushButton("Save Waypoints")
        btn_save.clicked.connect(self.save_waypoints)
        btn_layout.addWidget(btn_save)

        btn_load = QPushButton("Load Waypoints")
        btn_load.clicked.connect(self.load_waypoints)
        btn_layout.addWidget(btn_load)

        waypoint_layout.addLayout(btn_layout)
        layout.addWidget(waypoint_group)

        return tab

    def create_dh_parameters_tab(self):
        """Create DH parameters tab"""
        tab = QWidget()
        layout = QVBoxLayout(tab)

        dh_group = QGroupBox("DH Parameter Table (Editable)")
        dh_layout = QVBoxLayout(dh_group)

        self.dh_table = QTableWidget(5, 4)
        self.dh_table.setHorizontalHeaderLabels(["θ (deg)", "d (mm)", "a (mm)", "α (deg)"])
        self.dh_table.setVerticalHeaderLabels(["Joint 1", "Joint 2", "Joint 3", "Joint 4", "End Correction"])

        # Fill in current DH parameters
        for i in range(5):
            for j in range(4):
                item = QTableWidgetItem(str(self.dh_params.dh_table[i, j]))
                self.dh_table.setItem(i, j, item)

        dh_layout.addWidget(self.dh_table)

        # Control buttons
        btn_layout = QHBoxLayout()

        btn_update = QPushButton("Update Parameters")
        btn_update.clicked.connect(self.update_dh_parameters)
        btn_layout.addWidget(btn_update)

        btn_reset = QPushButton("Reset to Default")
        btn_reset.clicked.connect(self.reset_dh_parameters)
        btn_layout.addWidget(btn_reset)

        dh_layout.addLayout(btn_layout)
        layout.addWidget(dh_group)

        return tab

    def create_path_planning_tab(self):
        """Create path planning tab"""
        tab = QWidget()
        layout = QVBoxLayout(tab)

        # Path planning control
        plan_group = QGroupBox("Path Planning")
        plan_layout = QGridLayout(plan_group)

        btn_plan = QPushButton("Plan Path")
        btn_plan.clicked.connect(self.plan_trajectory)
        plan_layout.addWidget(btn_plan, 0, 0)

        btn_simulate = QPushButton("Animation Simulation")
        btn_simulate.clicked.connect(self.simulate_trajectory)
        plan_layout.addWidget(btn_simulate, 0, 1)

        btn_execute = QPushButton("Execute Path")
        btn_execute.clicked.connect(self.execute_trajectory)
        plan_layout.addWidget(btn_execute, 1, 0)

        self.auto_execute_cb = QCheckBox("Auto Execute")
        plan_layout.addWidget(self.auto_execute_cb, 1, 1)

        btn_analysis = QPushButton("Trajectory Analysis Plots")
        btn_analysis.clicked.connect(self.create_trajectory_analysis_plots)
        plan_layout.addWidget(btn_analysis, 2, 0, 1, 2)

        layout.addWidget(plan_group)

        # Trajectory information
        info_group = QGroupBox("Trajectory Information")
        info_layout = QVBoxLayout(info_group)

        self.trajectory_info = QTextEdit()
        self.trajectory_info.setMaximumHeight(200)
        info_layout.addWidget(self.trajectory_info)

        layout.addWidget(info_group)

        return tab

    def create_visualization_panel(self):
        """Create 3D visualization panel"""
        panel = QWidget()
        layout = QVBoxLayout(panel)

        # Create matplotlib canvas
        self.robot_visualizer = RobotVisualizer(self.forward_kin)
        canvas = FigureCanvas(self.robot_visualizer.fig)
        layout.addWidget(canvas)

        return panel

    def on_joint_changed(self, joint_index, value):
        """Handler when joint angle changes"""
        # Use absolute angle value directly
        self.current_angles[joint_index] = value
        self.joint_spinboxes[joint_index].setValue(value)
        self.update_display()

    def on_joint_spinbox_changed(self, joint_index, value):
        """Handler when joint spinbox changes"""
        # Use absolute angle value directly
        self.current_angles[joint_index] = value
        self.joint_sliders[joint_index].setValue(value)
        self.update_display()

    def update_display(self):
        """Update display"""
        # Calculate forward kinematics (returns X-Y swapped coordinates)
        end_pos, _, _ = self.forward_kin.forward_kinematics(self.current_angles)
        pitch = self.forward_kin.get_end_effector_pitch(self.current_angles)

        # Update end-effector position display
        self.ee_x_label.setText(f"{end_pos[0]:.1f} mm")
        self.ee_y_label.setText(f"{end_pos[1]:.1f} mm")
        self.ee_z_label.setText(f"{end_pos[2]:.1f} mm")
        self.ee_pitch_label.setText(f"{pitch:.1f}°")

        # Update 3D visualization (pass only position for drawing)
        waypoints_pos = [wp[:3] for wp in self.waypoints] if self.waypoints else []
        self.robot_visualizer.draw_robot(self.current_angles, waypoints_pos, self.trajectory_points)

    def record_current_waypoint(self):
        """Record current position with pitch"""
        end_pos, _, _ = self.forward_kin.forward_kinematics(self.current_angles)
        pitch = self.forward_kin.get_end_effector_pitch(self.current_angles)
        # Store as [x, y, z, pitch]
        waypoint = np.array([end_pos[0], end_pos[1], end_pos[2], pitch])
        self.waypoints.append(waypoint)
        self.update_waypoint_table()
        self.update_display()

    def add_manual_waypoint(self):
        """Add manually input waypoint with pitch"""
        x = self.manual_x.value()
        y = self.manual_y.value()
        z = self.manual_z.value()
        pitch = self.manual_pitch.value()
        self.waypoints.append(np.array([x, y, z, pitch]))
        self.update_waypoint_table()
        self.update_display()

    def update_waypoint_table(self):
        """Update waypoint table"""
        self.waypoint_table.setRowCount(len(self.waypoints))
        for i, wp in enumerate(self.waypoints):
            self.waypoint_table.setItem(i, 0, QTableWidgetItem(str(i+1)))
            self.waypoint_table.setItem(i, 1, QTableWidgetItem(f"{wp[0]:.1f}"))
            self.waypoint_table.setItem(i, 2, QTableWidgetItem(f"{wp[1]:.1f}"))
            self.waypoint_table.setItem(i, 3, QTableWidgetItem(f"{wp[2]:.1f}"))
            # Handle both old 3D waypoints and new 4D waypoints
            pitch = wp[3] if len(wp) > 3 else 0.0
            self.waypoint_table.setItem(i, 4, QTableWidgetItem(f"{pitch:.1f}"))

    def clear_waypoints(self):
        """Clear all waypoints"""
        self.waypoints.clear()
        self.trajectory_points.clear()
        self.trajectory_angles.clear()
        self.update_waypoint_table()
        self.update_display()

    def delete_selected_waypoint(self):
        """Delete selected waypoint"""
        current_row = self.waypoint_table.currentRow()
        if current_row >= 0 and current_row < len(self.waypoints):
            del self.waypoints[current_row]
            self.update_waypoint_table()
            self.update_display()

    def save_waypoints(self):
        """Save waypoints to file"""
        filename, _ = QFileDialog.getSaveFileName(self, "Save Waypoints", "", "JSON Files (*.json)")
        if filename:
            data = {
                'waypoints': [wp.tolist() for wp in self.waypoints],
                'dh_parameters': self.dh_params.dh_table.tolist()
            }
            with open(filename, 'w') as f:
                json.dump(data, f, indent=2)

    def load_waypoints(self):
        """Load waypoints from file"""
        filename, _ = QFileDialog.getOpenFileName(self, "Load Waypoints", "", "JSON Files (*.json)")
        if filename:
            with open(filename, 'r') as f:
                data = json.load(f)

            self.waypoints = [np.array(wp) for wp in data['waypoints']]
            self.update_waypoint_table()
            self.update_display()

    def update_dh_parameters(self):
        """Update DH parameters"""
        for i in range(5):
            for j in range(4):
                item = self.dh_table.item(i, j)
                if item:
                    self.dh_params.dh_table[i, j] = float(item.text())

    def reset_dh_parameters(self):
        """Reset DH parameters to default values"""
        self.dh_params = DHParameters()
        for i in range(5):
            for j in range(4):
                item = QTableWidgetItem(str(self.dh_params.dh_table[i, j]))
                self.dh_table.setItem(i, j, item)

    def plan_trajectory(self):
        """Plan trajectory"""
        if len(self.waypoints) < 2:
            QMessageBox.warning(self, "Warning", "At least 2 waypoints are required to plan a trajectory")
            return

        # Plan trajectory
        self.trajectory_points, self.trajectory_angles = self.path_planner.generate_trajectory(
            self.waypoints, self.current_angles
        )

        # Update trajectory information
        info_text = f"Trajectory planning complete!\n"
        info_text += f"Number of waypoints: {len(self.waypoints)}\n"
        info_text += f"Trajectory points: {len(self.trajectory_points)}\n\n"

        for i, (point, angles) in enumerate(zip(self.trajectory_points, self.trajectory_angles)):
            pitch = point[3] if len(point) > 3 else 0.0
            info_text += f"Point {i+1}: X={point[0]:.1f}, Y={point[1]:.1f}, Z={point[2]:.1f}, Pitch={pitch:.1f}°\n"
            info_text += f"  Angles: [{angles[0]:.1f}°, {angles[1]:.1f}°, {angles[2]:.1f}°, {angles[3]:.1f}°]\n"

        self.trajectory_info.setText(info_text)
        self.update_display()

    def simulate_trajectory(self):
        """Animate trajectory simulation"""
        if len(self.trajectory_angles) == 0:
            QMessageBox.warning(self, "Warning", "Please plan trajectory first")
            return

        # Create animation window
        self.create_animation_window()

    def create_animation_window(self):
        """Create animation window"""
        self.anim_fig, self.anim_ax = plt.subplots(figsize=(10, 8), subplot_kw={'projection': '3d'})

        def animate(frame):
            if frame < len(self.trajectory_angles):
                angles = self.trajectory_angles[frame]
                self.anim_ax.clear()

                # Set axes
                limit = 400
                self.anim_ax.set_xlim([-limit, limit])
                self.anim_ax.set_ylim([-limit, limit])
                self.anim_ax.set_zlim([0, limit])
                self.anim_ax.set_xlabel('X (mm)')
                self.anim_ax.set_ylabel('Y (mm)')
                self.anim_ax.set_zlabel('Z (mm)')
                self.anim_ax.set_title(f'Robot Arm Trajectory Simulation - Step {frame+1}/{len(self.trajectory_angles)}')

                # Draw robot arm (positions already X-Y swapped)
                positions = self.forward_kin.get_all_joint_positions(angles)
                self.anim_ax.plot(positions[:, 0], positions[:, 1], positions[:, 2],
                                'b-o', linewidth=3, markersize=8)

                # Draw trajectory
                if frame > 0:
                    past_points = self.trajectory_points[:frame+1]
                    past_points = np.array(past_points)
                    self.anim_ax.plot(past_points[:, 0], past_points[:, 1], past_points[:, 2],
                                    'g-', linewidth=2, alpha=0.7)

                # Draw target waypoints
                if len(self.waypoints) > 0:
                    waypoints = np.array(self.waypoints)
                    self.anim_ax.scatter(waypoints[:, 0], waypoints[:, 1], waypoints[:, 2],
                                       s=100, c='red', marker='^')

        # Create animation and save reference to prevent garbage collection
        self.animation = animation.FuncAnimation(self.anim_fig, animate, frames=len(self.trajectory_angles),
                                     interval=500, repeat=True)
        plt.show()

    def execute_trajectory(self):
        """Execute trajectory (send to actual robot arm)"""
        if len(self.trajectory_angles) == 0:
            QMessageBox.warning(self, "Warning", "Please plan trajectory first")
            return

        reply = QMessageBox.question(self, "Confirm Execution",
                                   f"About to execute trajectory with {len(self.trajectory_angles)} actions\n"
                                   "Are you sure you want to control the actual robot arm?",
                                   QMessageBox.Yes | QMessageBox.No)

        if reply == QMessageBox.Yes:
            # Here you can connect to actual serial port control
            # For now just display angle sequence
            print("Executing trajectory:")
            for i, angles in enumerate(self.trajectory_angles):
                print(f"Step {i+1}: {angles}")

            QMessageBox.information(self, "Execution Complete", "Trajectory execution finished")

    def create_trajectory_analysis_plots(self):
        """Create comprehensive trajectory analysis plots"""
        if len(self.trajectory_angles) == 0:
            QMessageBox.warning(self, "Warning", "Please plan trajectory first")
            return

        # Convert to numpy arrays
        angles_array = np.array(self.trajectory_angles)  # Shape: (n_steps, 4)
        points_array = np.array([p[:3] for p in self.trajectory_points])  # Shape: (n_steps, 3)

        n_steps = len(self.trajectory_angles)
        time_steps = np.arange(n_steps)
        dt = 1.0  # Time step (normalized, can be adjusted)

        # Calculate joint velocities (first derivative)
        joint_velocities = np.zeros_like(angles_array)
        if n_steps > 1:
            joint_velocities[1:] = np.diff(angles_array, axis=0) / dt
            joint_velocities[0] = joint_velocities[1]  # Approximate first point

        # Calculate joint accelerations (second derivative)
        joint_accelerations = np.zeros_like(angles_array)
        if n_steps > 2:
            joint_accelerations[1:] = np.diff(joint_velocities, axis=0) / dt
            joint_accelerations[0] = joint_accelerations[1]  # Approximate first point

        # Calculate end effector velocities
        ee_velocities = np.zeros_like(points_array)
        if n_steps > 1:
            ee_velocities[1:] = np.diff(points_array, axis=0) / dt
            ee_velocities[0] = ee_velocities[1]

        # Calculate end effector velocity magnitude
        ee_velocity_magnitude = np.linalg.norm(ee_velocities, axis=1)

        # Calculate end effector accelerations
        ee_accelerations = np.zeros_like(points_array)
        if n_steps > 2:
            ee_accelerations[1:] = np.diff(ee_velocities, axis=0) / dt
            ee_accelerations[0] = ee_accelerations[1]

        # Calculate end effector acceleration magnitude
        ee_acceleration_magnitude = np.linalg.norm(ee_accelerations, axis=1)

        # Create figure with subplots
        fig = plt.figure(figsize=(16, 12))
        fig.suptitle('Trajectory Analysis', fontsize=14, fontweight='bold')

        # Color scheme for joints
        joint_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        joint_labels = ['Joint 1 (Base)', 'Joint 2 (Upper Arm)', 'Joint 3 (Forearm)', 'Joint 4 (Gripper)']

        # 1. Joint Angles Position Plot
        ax1 = fig.add_subplot(3, 3, 1)
        for i in range(4):
            ax1.plot(time_steps, angles_array[:, i], color=joint_colors[i],
                    label=joint_labels[i], linewidth=2, marker='o', markersize=3)
        ax1.set_xlabel('Step')
        ax1.set_ylabel('Angle (°)')
        ax1.set_title('Joint Angles Position')
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)

        # 2. End Effector 3D Path
        ax2 = fig.add_subplot(3, 3, 2, projection='3d')
        ax2.plot(points_array[:, 0], points_array[:, 1], points_array[:, 2],
                'b-', linewidth=2, label='Path')
        ax2.scatter(points_array[0, 0], points_array[0, 1], points_array[0, 2],
                   c='green', s=100, marker='o', label='Start')
        ax2.scatter(points_array[-1, 0], points_array[-1, 1], points_array[-1, 2],
                   c='red', s=100, marker='s', label='End')
        # Plot waypoints
        if len(self.waypoints) > 0:
            waypoints = np.array([w[:3] for w in self.waypoints])
            ax2.scatter(waypoints[:, 0], waypoints[:, 1], waypoints[:, 2],
                       c='yellow', s=80, marker='^', label='Waypoints', edgecolors='black')
        ax2.set_xlabel('X (mm)')
        ax2.set_ylabel('Y (mm)')
        ax2.set_zlabel('Z (mm)')
        ax2.set_title('End Effector 3D Path')
        ax2.legend(fontsize=8)

        # 3. End Effector XYZ Position over time
        ax3 = fig.add_subplot(3, 3, 3)
        ax3.plot(time_steps, points_array[:, 0], 'r-', label='X', linewidth=2, marker='o', markersize=3)
        ax3.plot(time_steps, points_array[:, 1], 'g-', label='Y', linewidth=2, marker='s', markersize=3)
        ax3.plot(time_steps, points_array[:, 2], 'b-', label='Z', linewidth=2, marker='^', markersize=3)
        ax3.set_xlabel('Step')
        ax3.set_ylabel('Position (mm)')
        ax3.set_title('End Effector Position (X, Y, Z)')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 4. Joint Velocities Plot
        ax4 = fig.add_subplot(3, 3, 4)
        for i in range(4):
            ax4.plot(time_steps, joint_velocities[:, i], color=joint_colors[i],
                    label=joint_labels[i], linewidth=2, marker='o', markersize=3)
        ax4.set_xlabel('Step')
        ax4.set_ylabel('Angular Velocity (°/step)')
        ax4.set_title('Joint Angular Velocities')
        ax4.legend(fontsize=8)
        ax4.grid(True, alpha=0.3)

        # 5. End Effector Velocity Components
        ax5 = fig.add_subplot(3, 3, 5)
        ax5.plot(time_steps, ee_velocities[:, 0], 'r-', label='Vx', linewidth=2, marker='o', markersize=3)
        ax5.plot(time_steps, ee_velocities[:, 1], 'g-', label='Vy', linewidth=2, marker='s', markersize=3)
        ax5.plot(time_steps, ee_velocities[:, 2], 'b-', label='Vz', linewidth=2, marker='^', markersize=3)
        ax5.plot(time_steps, ee_velocity_magnitude, 'k--', label='|V|', linewidth=2)
        ax5.set_xlabel('Step')
        ax5.set_ylabel('Velocity (mm/step)')
        ax5.set_title('End Effector Velocity')
        ax5.legend()
        ax5.grid(True, alpha=0.3)

        # 6. End Effector Velocity Magnitude
        ax6 = fig.add_subplot(3, 3, 6)
        ax6.fill_between(time_steps, 0, ee_velocity_magnitude, alpha=0.3, color='blue')
        ax6.plot(time_steps, ee_velocity_magnitude, 'b-', linewidth=2)
        ax6.set_xlabel('Step')
        ax6.set_ylabel('Speed (mm/step)')
        ax6.set_title('End Effector Speed (Magnitude)')
        ax6.grid(True, alpha=0.3)

        # 7. Joint Accelerations Plot
        ax7 = fig.add_subplot(3, 3, 7)
        for i in range(4):
            ax7.plot(time_steps, joint_accelerations[:, i], color=joint_colors[i],
                    label=joint_labels[i], linewidth=2, marker='o', markersize=3)
        ax7.set_xlabel('Step')
        ax7.set_ylabel('Angular Acceleration (°/step²)')
        ax7.set_title('Joint Angular Accelerations')
        ax7.legend(fontsize=8)
        ax7.grid(True, alpha=0.3)

        # 8. End Effector Acceleration Components
        ax8 = fig.add_subplot(3, 3, 8)
        ax8.plot(time_steps, ee_accelerations[:, 0], 'r-', label='Ax', linewidth=2, marker='o', markersize=3)
        ax8.plot(time_steps, ee_accelerations[:, 1], 'g-', label='Ay', linewidth=2, marker='s', markersize=3)
        ax8.plot(time_steps, ee_accelerations[:, 2], 'b-', label='Az', linewidth=2, marker='^', markersize=3)
        ax8.plot(time_steps, ee_acceleration_magnitude, 'k--', label='|A|', linewidth=2)
        ax8.set_xlabel('Step')
        ax8.set_ylabel('Acceleration (mm/step²)')
        ax8.set_title('End Effector Acceleration')
        ax8.legend()
        ax8.grid(True, alpha=0.3)

        # 9. End Effector Acceleration Magnitude
        ax9 = fig.add_subplot(3, 3, 9)
        ax9.fill_between(time_steps, 0, ee_acceleration_magnitude, alpha=0.3, color='red')
        ax9.plot(time_steps, ee_acceleration_magnitude, 'r-', linewidth=2)
        ax9.set_xlabel('Step')
        ax9.set_ylabel('Acceleration (mm/step²)')
        ax9.set_title('End Effector Acceleration (Magnitude)')
        ax9.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.subplots_adjust(top=0.93)
        plt.show()

        # Print summary statistics
        print("\n=== Trajectory Analysis Summary ===")
        print(f"Number of steps: {n_steps}")
        print(f"\nJoint Angle Ranges (°):")
        for i in range(4):
            print(f"  {joint_labels[i]}: {angles_array[:, i].min():.1f} to {angles_array[:, i].max():.1f}")
        print(f"\nEnd Effector Position Range (mm):")
        print(f"  X: {points_array[:, 0].min():.1f} to {points_array[:, 0].max():.1f}")
        print(f"  Y: {points_array[:, 1].min():.1f} to {points_array[:, 1].max():.1f}")
        print(f"  Z: {points_array[:, 2].min():.1f} to {points_array[:, 2].max():.1f}")
        print(f"\nMax End Effector Speed: {ee_velocity_magnitude.max():.2f} mm/step")
        print(f"Max End Effector Acceleration: {ee_acceleration_magnitude.max():.2f} mm/step²")
        print(f"\nMax Joint Velocities (°/step):")
        for i in range(4):
            print(f"  {joint_labels[i]}: {np.abs(joint_velocities[:, i]).max():.2f}")
        print(f"\nMax Joint Accelerations (°/step²):")
        for i in range(4):
            print(f"  {joint_labels[i]}: {np.abs(joint_accelerations[:, i]).max():.2f}")

def main():
    app = QApplication(sys.argv)

    # Set application style
    app.setStyle('Fusion')

    # Create main window
    window = KinematicsControlGUI()
    window.show()

    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
