#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Robot Arm Integrated Control System
Combines kinematics control with actual serial port communication
"""

import sys
import time
import numpy as np
import serial
import serial.tools.list_ports
import cv2
from PyQt5.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, QHBoxLayout,
                             QWidget, QLabel, QPushButton, QGroupBox, QTextEdit,
                             QTabWidget, QMessageBox, QComboBox, QCheckBox, QGridLayout,
                             QSlider, QSpinBox)
from PyQt5.QtCore import Qt, pyqtSignal, QThread, QTimer
from PyQt5.QtGui import QFont, QImage, QPixmap

# Import kinematics control system
from kinematics_control import (KinematicsControlGUI, DHParameters,
                               ForwardKinematics, InverseKinematics, PathPlanner)

class IntegratedRobotController(QMainWindow):
    """Integrated Robot Arm Controller"""

    def __init__(self):
        super().__init__()

        # Initialize kinematics system
        self.dh_params = DHParameters()
        self.forward_kin = ForwardKinematics(self.dh_params)
        self.inverse_kin = InverseKinematics(self.dh_params, self.forward_kin)
        self.path_planner = PathPlanner(self.forward_kin, self.inverse_kin)

        # Serial port connection
        self.serial_port = None
        self.is_connected = False

        # Trajectory execution related
        self.trajectory_angles = []
        self.execution_timer = QTimer()
        self.execution_timer.timeout.connect(self.execute_next_step)
        self.current_step = 0

        # Visual monitoring related
        self.camera = None
        self.camera_timer = QTimer()
        self.camera_timer.timeout.connect(self.update_camera_frame)
        self.is_camera_running = False

        # Real-time control related (servo motor angles)
        self.real_time_control = False
        self.last_angles = [90, 90, 90, 90]  # Servo motor initial position
        self.send_delay_timer = QTimer()
        self.send_delay_timer.setSingleShot(True)
        self.send_delay_timer.timeout.connect(self.delayed_send_angles)
        self.pending_angles = None

        self.init_ui()

    def init_ui(self):
        """Initialize UI"""
        self.setWindowTitle("Robot Arm Integrated Control System v1.0")
        self.setGeometry(100, 100, 1200, 800)

        # Main widget
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QVBoxLayout(main_widget)

        # Connection status panel
        connection_panel = self.create_connection_panel()
        layout.addWidget(connection_panel)

        # Tab pages
        tabs = QTabWidget()

        # Kinematics control tab
        kinematics_tab = self.create_kinematics_tab()
        tabs.addTab(kinematics_tab, "Kinematics Control")

        # Trajectory execution tab
        execution_tab = self.create_execution_tab()
        tabs.addTab(execution_tab, "Trajectory Execution")

        # Visual monitoring tab
        vision_tab = self.create_vision_tab()
        tabs.addTab(vision_tab, "Visual Monitoring")

        layout.addWidget(tabs)

    def create_connection_panel(self):
        """Create connection panel"""
        panel = QGroupBox("Arduino Connection")
        layout = QHBoxLayout(panel)

        # Serial port selection
        self.port_combo = QComboBox()
        self.refresh_ports()
        layout.addWidget(QLabel("Serial Port:"))
        layout.addWidget(self.port_combo)

        # Connection buttons
        self.btn_refresh = QPushButton("Refresh")
        self.btn_refresh.clicked.connect(self.refresh_ports)
        layout.addWidget(self.btn_refresh)

        self.btn_connect = QPushButton("Connect")
        self.btn_connect.clicked.connect(self.connect_arduino)
        layout.addWidget(self.btn_connect)

        self.btn_disconnect = QPushButton("Disconnect")
        self.btn_disconnect.clicked.connect(self.disconnect_arduino)
        self.btn_disconnect.setEnabled(False)
        layout.addWidget(self.btn_disconnect)

        # Status indicator
        self.connection_status = QLabel("Not Connected")
        self.connection_status.setStyleSheet("QLabel { background-color: red; color: white; padding: 5px; border-radius: 3px; }")
        layout.addWidget(self.connection_status)

        # Real-time control switch
        from PyQt5.QtWidgets import QCheckBox
        self.realtime_checkbox = QCheckBox("Real-time Control")
        self.realtime_checkbox.setToolTip("When enabled, the physical robot arm moves synchronously when dragging sliders")
        self.realtime_checkbox.toggled.connect(self.toggle_realtime_control)
        layout.addWidget(self.realtime_checkbox)

        return panel

    def create_kinematics_tab(self):
        """Create kinematics control tab"""
        # Directly embed kinematics control GUI
        kinematics_widget = KinematicsControlGUI()

        # Store reference to kinematics control widget
        self.kinematics_widget = kinematics_widget

        # Override trajectory planning function to sync data and enable execution button
        original_plan = kinematics_widget.plan_trajectory

        def integrated_plan():
            # Execute original planning
            original_plan()

            # Sync trajectory data to main controller
            if hasattr(kinematics_widget, 'trajectory_angles') and len(kinematics_widget.trajectory_angles) > 0:
                self.trajectory_angles = []
                for angles in kinematics_widget.trajectory_angles:
                    # Ensure only first 4 joint angles are taken
                    if len(angles) >= 4:
                        self.trajectory_angles.append(angles[:4])
                    else:
                        self.trajectory_angles.append(angles)

                # Enable execution button
                if hasattr(self, 'btn_start_execution'):
                    self.btn_start_execution.setEnabled(True)

                # Log message
                self.log_message(f"Trajectory planning complete, {len(self.trajectory_angles)} steps, synced to execution tab")
                self.log_message("Please switch to 'Trajectory Execution' tab to start execution")

        kinematics_widget.plan_trajectory = integrated_plan

        # Modify trajectory execution function to use actual serial port
        original_execute = kinematics_widget.execute_trajectory

        def integrated_execute():
            # Check connection status
            if not self.is_connected:
                QMessageBox.warning(self, "Connection Error", "Please connect to Arduino first")
                return

            # Get trajectory angles and ensure only first 4 joints (controllable joints) are used
            if hasattr(kinematics_widget, 'trajectory_angles') and len(kinematics_widget.trajectory_angles) > 0:
                self.trajectory_angles = []
                for angles in kinematics_widget.trajectory_angles:
                    # Ensure only first 4 joint angles are taken
                    if len(angles) >= 4:
                        self.trajectory_angles.append(angles[:4])
                    else:
                        self.trajectory_angles.append(angles)

                # Show trajectory preview
                self.log_message(f"Preparing to execute trajectory, {len(self.trajectory_angles)} steps")
                for i, angles in enumerate(self.trajectory_angles):
                    angle_str = ", ".join([f"{a:.1f}°" for a in angles])
                    self.log_message(f"  Step {i+1}: [{angle_str}]")
            else:
                QMessageBox.warning(self, "Trajectory Error", "Please plan trajectory first")
                return

            if len(self.trajectory_angles) == 0:
                QMessageBox.warning(self, "Trajectory Error", "No executable trajectory")
                return

            # Confirm execution
            reply = QMessageBox.question(self, "Confirm Execution",
                                       f"About to execute trajectory with {len(self.trajectory_angles)} steps\n"
                                       f"0.5 second interval per step, estimated {len(self.trajectory_angles)*0.5:.1f} seconds to complete\n"
                                       "Are you sure you want to control the actual robot arm?",
                                       QMessageBox.Yes | QMessageBox.No)

            if reply == QMessageBox.Yes:
                self.start_trajectory_execution()
            else:
                self.log_message("User cancelled trajectory execution")

        kinematics_widget.execute_trajectory = integrated_execute

        # Connect joint angle change signals for real-time control
        self.connect_joint_signals(kinematics_widget)

        return kinematics_widget

    def create_execution_tab(self):
        """Create trajectory execution tab"""
        tab = QWidget()
        layout = QVBoxLayout(tab)

        # Execution control
        control_group = QGroupBox("Trajectory Execution Control")
        control_layout = QGridLayout(control_group)

        # First row: Load and execute
        self.btn_load_trajectory = QPushButton("Load Trajectory from Kinematics")
        self.btn_load_trajectory.clicked.connect(self.load_trajectory_from_kinematics)
        control_layout.addWidget(self.btn_load_trajectory, 0, 0)

        self.btn_start_execution = QPushButton("Start Trajectory Execution")
        self.btn_start_execution.clicked.connect(self.start_trajectory_execution)
        self.btn_start_execution.setEnabled(False)
        control_layout.addWidget(self.btn_start_execution, 0, 1)

        # Second row: Stop and test
        self.btn_stop_execution = QPushButton("Stop Execution")
        self.btn_stop_execution.clicked.connect(self.stop_trajectory_execution)
        self.btn_stop_execution.setEnabled(False)
        control_layout.addWidget(self.btn_stop_execution, 1, 0)

        self.btn_emergency_stop = QPushButton("Emergency Stop")
        self.btn_emergency_stop.clicked.connect(self.emergency_stop)
        self.btn_emergency_stop.setStyleSheet("QPushButton { background-color: red; color: white; font-weight: bold; }")
        control_layout.addWidget(self.btn_emergency_stop, 1, 1)

        # Third row: Test button
        self.btn_manual_test = QPushButton("Test Send Current Angles")
        self.btn_manual_test.clicked.connect(self.manual_send_test)
        self.btn_manual_test.setStyleSheet("QPushButton { background-color: orange; color: white; }")
        control_layout.addWidget(self.btn_manual_test, 2, 0, 1, 2)

        layout.addWidget(control_group)

        # Execution status
        status_group = QGroupBox("Execution Status")
        status_layout = QVBoxLayout(status_group)

        self.execution_info = QLabel("Waiting for trajectory...")
        self.execution_info.setAlignment(Qt.AlignCenter)
        self.execution_info.setFont(QFont("Arial", 12))
        status_layout.addWidget(self.execution_info)

        self.progress_info = QLabel("0 / 0")
        self.progress_info.setAlignment(Qt.AlignCenter)
        status_layout.addWidget(self.progress_info)

        layout.addWidget(status_group)

        # Communication log
        log_group = QGroupBox("Communication Log")
        log_layout = QVBoxLayout(log_group)

        self.communication_log = QTextEdit()
        self.communication_log.setMaximumHeight(300)
        log_layout.addWidget(self.communication_log)

        btn_clear_log = QPushButton("Clear Log")
        btn_clear_log.clicked.connect(self.communication_log.clear)
        log_layout.addWidget(btn_clear_log)

        layout.addWidget(log_group)

        return tab

    def manual_send_test(self):
        """Manual test to send angles"""
        if self.is_connected and hasattr(self, 'kinematics_widget'):
            if hasattr(self.kinematics_widget, 'current_angles'):
                angles = self.kinematics_widget.current_angles[:4]
                self.safe_log_message(f"Manual test send: {angles}")
                self.send_angles_to_arduino(angles, "Manual test")
            else:
                self.safe_log_message("Cannot get current angles")
        else:
            self.safe_log_message("Please connect to Arduino first")

    def load_trajectory_from_kinematics(self):
        """Load trajectory from kinematics controller"""
        if hasattr(self, 'kinematics_widget'):
            if hasattr(self.kinematics_widget, 'trajectory_angles') and len(self.kinematics_widget.trajectory_angles) > 0:
                self.trajectory_angles = []
                for angles in self.kinematics_widget.trajectory_angles:
                    # Ensure only first 4 joint angles are taken
                    if len(angles) >= 4:
                        self.trajectory_angles.append(angles[:4])
                    else:
                        self.trajectory_angles.append(angles)

                # Enable execution button
                self.btn_start_execution.setEnabled(True)

                # Update display
                self.execution_info.setText(f"Trajectory loaded\n{len(self.trajectory_angles)} steps total")
                self.progress_info.setText(f"0 / {len(self.trajectory_angles)}")

                # Show trajectory preview
                self.log_message(f"=== Trajectory loaded, {len(self.trajectory_angles)} steps total ===")
                for i, angles in enumerate(self.trajectory_angles):
                    angle_str = ", ".join([f"{a:.1f}°" for a in angles])
                    self.log_message(f"Step {i+1}: [{angle_str}]")

                self.log_message("Trajectory loaded, you can click 'Start Trajectory Execution'")
            else:
                QMessageBox.warning(self, "Load Failed", "No trajectory in kinematics controller\nPlease plan trajectory in 'Kinematics Control' tab first")
                self.log_message("Load failed: No trajectory data found")
        else:
            QMessageBox.warning(self, "Load Failed", "Kinematics controller not initialized")
            self.log_message("Load failed: Kinematics controller not initialized")

    def connect_joint_signals(self, kinematics_widget):
        """Connect joint control signals for real-time control"""
        try:
            # Store widget reference
            self.kinematics_widget = kinematics_widget

            # Directly override update display function
            original_update_display = kinematics_widget.update_display

            def enhanced_update_display():
                # Execute original update function
                original_update_display()

                # If real-time control is enabled, send new angles
                if hasattr(self, 'real_time_control') and self.real_time_control and self.is_connected:
                    try:
                        # Get all current angles
                        if hasattr(kinematics_widget, 'current_angles'):
                            current_angles = kinematics_widget.current_angles.copy()
                            self.send_current_angles_with_delay(current_angles)
                    except Exception as e:
                        self.safe_log_message(f"Real-time control send failed: {str(e)}")

            # Replace function
            kinematics_widget.update_display = enhanced_update_display

            self.safe_log_message("Joint signals connected successfully")

        except Exception as e:
            # If communication_log hasn't been created during initialization, use print
            if hasattr(self, 'communication_log'):
                self.log_message(f"Failed to connect joint signals: {str(e)}")
            else:
                print(f"Failed to connect joint signals: {str(e)}")

    def toggle_realtime_control(self, enabled):
        """Toggle real-time control mode"""
        self.real_time_control = enabled
        if enabled:
            if self.is_connected:
                self.safe_log_message("Real-time control mode enabled")
                # Immediately send current angles (but ensure kinematics widget is fully initialized)
                if hasattr(self, 'kinematics_widget') and hasattr(self.kinematics_widget, 'current_angles'):
                    self.safe_log_message(f"Current angles: {self.kinematics_widget.current_angles}")
                    self.send_current_angles_with_delay()
                else:
                    self.safe_log_message("Waiting for kinematics system initialization...")
            else:
                if hasattr(self, 'realtime_checkbox'):
                    self.realtime_checkbox.setChecked(False)
                QMessageBox.warning(self, "Real-time Control", "Please connect to Arduino before enabling real-time control")
        else:
            self.safe_log_message("Real-time control mode disabled")
            self.send_delay_timer.stop()

    def on_joint_angle_changed(self, joint_index, angle):
        """Handler when joint angle changes (backup function)"""
        # This function is mainly used for replacement method in connect_joint_signals
        if self.real_time_control and self.is_connected:
            self.safe_log_message(f"Joint {joint_index} changed to {angle}°")

    def send_current_angles_with_delay(self, angles=None):
        """Send current angles with delay (avoid sending too frequently)"""
        if not self.real_time_control or not self.is_connected:
            return

        if angles is None:
            # Try to get current angles from kinematics widget
            if hasattr(self, 'kinematics_widget') and hasattr(self.kinematics_widget, 'current_angles'):
                angles = self.kinematics_widget.current_angles.copy()
            else:
                return  # If cannot get angles, don't send

        # Ensure angles is a valid list or array
        if angles is not None:
            try:
                # Convert to list and take only first 4
                if hasattr(angles, 'tolist'):
                    angles = angles.tolist()
                if isinstance(angles, (list, tuple)) and len(angles) >= 4:
                    self.pending_angles = list(angles[:4])
                    # Reset timer to avoid sending too frequently
                    self.send_delay_timer.stop()
                    self.send_delay_timer.start(100)  # 100ms delay
            except Exception as e:
                self.safe_log_message(f"Angle processing error: {str(e)}")

    def delayed_send_angles(self):
        """Delayed angle sending"""
        if (self.pending_angles is not None and
            self.real_time_control and
            self.is_connected):
            # Check if angles have changed
            angles_changed = True
            if hasattr(self, 'last_angles') and self.last_angles is not None:
                try:
                    # Safe array comparison
                    import numpy as np
                    angles_changed = not np.array_equal(self.pending_angles, self.last_angles)
                except:
                    # If comparison fails, assume changed
                    angles_changed = True

            if angles_changed:
                success = self.send_angles_to_arduino(self.pending_angles, log_prefix="Real-time")
                if success:
                    self.last_angles = self.pending_angles.copy() if self.pending_angles is not None else None

            self.pending_angles = None

    def refresh_ports(self):
        """Refresh serial ports"""
        self.port_combo.clear()
        ports = serial.tools.list_ports.comports()
        for port in ports:
            self.port_combo.addItem(f"{port.device} - {port.description}")

    def connect_arduino(self):
        """Connect to Arduino"""
        if self.port_combo.currentText():
            port = self.port_combo.currentText().split(' - ')[0]
            try:
                self.serial_port = serial.Serial(port, 115200, timeout=1)
                time.sleep(2)  # Wait for Arduino initialization
                self.is_connected = True

                self.connection_status.setText("Connected")
                self.connection_status.setStyleSheet("QLabel { background-color: green; color: white; padding: 5px; border-radius: 3px; }")

                self.btn_connect.setEnabled(False)
                self.btn_disconnect.setEnabled(True)
                self.btn_start_execution.setEnabled(True)
                self.realtime_checkbox.setEnabled(True)

                self.safe_log_message("Arduino connected successfully")

            except Exception as e:
                QMessageBox.critical(self, "Connection Error", f"Cannot connect to Arduino:\n{str(e)}")
                self.safe_log_message(f"Connection error: {str(e)}")

    def disconnect_arduino(self):
        """Disconnect Arduino"""
        if self.serial_port and self.serial_port.is_open:
            self.serial_port.close()

        self.is_connected = False
        self.connection_status.setText("Not Connected")
        self.connection_status.setStyleSheet("QLabel { background-color: red; color: white; padding: 5px; border-radius: 3px; }")

        self.btn_connect.setEnabled(True)
        self.btn_disconnect.setEnabled(False)
        self.btn_start_execution.setEnabled(False)
        self.realtime_checkbox.setEnabled(False)
        self.realtime_checkbox.setChecked(False)
        self.real_time_control = False
        self.send_delay_timer.stop()

        self.safe_log_message("Arduino disconnected")

    def send_angles_to_arduino(self, angles, log_prefix="Send"):
        """Send angles to Arduino"""
        if self.is_connected and self.serial_port:
            try:
                # Ensure only first 4 joint angles are used
                if len(angles) >= 4:
                    cmd_angles = angles[:4]
                else:
                    cmd_angles = list(angles) + [0] * (4 - len(angles))  # Pad to 4

                command = f"{cmd_angles[0]:.1f},{cmd_angles[1]:.1f},{cmd_angles[2]:.1f},{cmd_angles[3]:.1f}\n"
                self.serial_port.write(command.encode())

                # Adjust log display based on whether it's real-time control
                if log_prefix == "Real-time":
                    # Simplify log for real-time control
                    angle_str = ", ".join([f"{a:.0f}°" for a in cmd_angles])
                    self.safe_log_message(f"Real-time: [{angle_str}]")
                else:
                    self.safe_log_message(f"{log_prefix}: {command.strip()}")

                # Read Arduino response (skip for real-time control to improve efficiency)
                if log_prefix != "Real-time":
                    time.sleep(0.1)
                    while self.serial_port.in_waiting:
                        response = self.serial_port.readline().decode().strip()
                        if response:
                            self.safe_log_message(f"Arduino: {response}")

                return True
            except Exception as e:
                self.safe_log_message(f"Send error: {str(e)}")
                return False
        return False

    def start_trajectory_execution(self):
        """Start trajectory execution"""
        self.log_message("=== Starting trajectory execution ===")
        self.log_message(f"Connection status: {self.is_connected}")
        self.log_message(f"Serial port object: {self.serial_port is not None}")
        self.log_message(f"Trajectory steps: {len(self.trajectory_angles)}")

        if len(self.trajectory_angles) == 0:
            QMessageBox.warning(self, "Trajectory Error", "No executable trajectory")
            return

        if not self.is_connected:
            QMessageBox.warning(self, "Connection Error", "Please connect to Arduino first")
            return

        if not self.serial_port:
            QMessageBox.warning(self, "Serial Port Error", "Serial port not initialized")
            return

        # Validate trajectory data
        valid_trajectory = True
        for i, angles in enumerate(self.trajectory_angles):
            if len(angles) < 4:
                self.log_message(f"Warning: Trajectory point {i+1} has less than 4 angles, will be padded with 0")

        self.current_step = 0
        self.btn_start_execution.setEnabled(False)
        self.btn_stop_execution.setEnabled(True)

        self.execution_info.setText("Executing trajectory...")
        self.update_progress()

        # Start timed execution - 0.5 seconds per point
        self.execution_timer.start(500)  # Execute one step every 500ms

        self.log_message(f"Starting trajectory execution, {len(self.trajectory_angles)} steps total")
        self.log_message(f"Trajectory preview: 0.5 second interval per step, estimated execution time {len(self.trajectory_angles)*0.5:.1f} seconds")

    def execute_next_step(self):
        """Execute next step"""
        if self.current_step < len(self.trajectory_angles):
            angles = self.trajectory_angles[self.current_step]

            # Display current execution angle info
            angle_str = ", ".join([f"{a:.1f}°" for a in angles[:4]])
            self.execution_info.setText(f"Executing step {self.current_step + 1}\nAngles: [{angle_str}]")
            self.log_message(f"Step {self.current_step + 1}/{len(self.trajectory_angles)}: Sending angles [{angle_str}]")

            success = self.send_angles_to_arduino(angles)

            if success:
                self.log_message(f"Step {self.current_step + 1} executed successfully")
                self.current_step += 1
                self.update_progress()
            else:
                self.log_message(f"Step {self.current_step + 1} execution failed")
                self.stop_trajectory_execution()
                QMessageBox.critical(self, "Execution Error", "Failed to send angles, trajectory execution stopped")
        else:
            # Execution complete
            self.stop_trajectory_execution()
            self.execution_info.setText("Trajectory execution complete!")
            QMessageBox.information(self, "Execution Complete", "Trajectory executed successfully")
            self.log_message("Trajectory execution complete")

    def stop_trajectory_execution(self):
        """Stop trajectory execution"""
        self.execution_timer.stop()
        self.btn_start_execution.setEnabled(True)
        self.btn_stop_execution.setEnabled(False)

        if self.current_step < len(self.trajectory_angles):
            self.execution_info.setText("Trajectory execution stopped")
            self.log_message("Trajectory execution manually stopped")

    def emergency_stop(self):
        """Emergency stop"""
        self.stop_trajectory_execution()

        # Send stop command or return to safe position
        if self.is_connected:
            safe_angles = [90, 90, 90, 90]  # Safe position set to 90 degrees
            self.send_angles_to_arduino(safe_angles)

        self.execution_info.setText("Emergency Stop!")
        self.log_message("Emergency stop executed")

        QMessageBox.warning(self, "Emergency Stop", "Emergency stop executed, robot arm returned to safe position")

    def update_progress(self):
        """Update progress display"""
        total = len(self.trajectory_angles)
        current = self.current_step
        self.progress_info.setText(f"{current} / {total}")

    def log_message(self, message):
        """Log message"""
        timestamp = time.strftime("%H:%M:%S")
        self.communication_log.append(f"[{timestamp}] {message}")

    def safe_log_message(self, message):
        """Safe log message, avoid errors during initialization"""
        if hasattr(self, 'communication_log'):
            self.log_message(message)
        else:
            print(f"[LOG] {message}")

    def closeEvent(self, event):
        """Cleanup when closing program"""
        self.stop_trajectory_execution()
        self.stop_camera()  # Close camera
        if self.is_connected:
            self.disconnect_arduino()
        event.accept()

    def create_vision_tab(self):
        """Create visual monitoring tab"""
        tab = QWidget()
        layout = QVBoxLayout(tab)

        # Camera control
        camera_control_group = QGroupBox("Camera Control")
        camera_control_layout = QHBoxLayout(camera_control_group)

        self.btn_start_camera = QPushButton("Open Camera")
        self.btn_start_camera.clicked.connect(self.start_camera)
        camera_control_layout.addWidget(self.btn_start_camera)

        self.btn_stop_camera = QPushButton("Close Camera")
        self.btn_stop_camera.clicked.connect(self.stop_camera)
        self.btn_stop_camera.setEnabled(False)
        camera_control_layout.addWidget(self.btn_stop_camera)

        # Camera selection
        camera_control_layout.addWidget(QLabel("Camera ID:"))
        self.camera_id_spin = QSpinBox()
        self.camera_id_spin.setMinimum(0)
        self.camera_id_spin.setMaximum(5)
        self.camera_id_spin.setValue(0)
        camera_control_layout.addWidget(self.camera_id_spin)

        layout.addWidget(camera_control_group)

        # Red point detection parameters
        detection_group = QGroupBox("Red Point Detection Parameters")
        detection_layout = QGridLayout(detection_group)

        # HSV lower limits
        detection_layout.addWidget(QLabel("H Lower:"), 0, 0)
        self.h_min_slider = QSlider(Qt.Horizontal)
        self.h_min_slider.setMinimum(0)
        self.h_min_slider.setMaximum(179)
        self.h_min_slider.setValue(0)
        detection_layout.addWidget(self.h_min_slider, 0, 1)
        self.h_min_label = QLabel("0")
        detection_layout.addWidget(self.h_min_label, 0, 2)
        self.h_min_slider.valueChanged.connect(lambda v: self.h_min_label.setText(str(v)))

        detection_layout.addWidget(QLabel("S Lower:"), 1, 0)
        self.s_min_slider = QSlider(Qt.Horizontal)
        self.s_min_slider.setMinimum(0)
        self.s_min_slider.setMaximum(255)
        self.s_min_slider.setValue(100)
        detection_layout.addWidget(self.s_min_slider, 1, 1)
        self.s_min_label = QLabel("100")
        detection_layout.addWidget(self.s_min_label, 1, 2)
        self.s_min_slider.valueChanged.connect(lambda v: self.s_min_label.setText(str(v)))

        detection_layout.addWidget(QLabel("V Lower:"), 2, 0)
        self.v_min_slider = QSlider(Qt.Horizontal)
        self.v_min_slider.setMinimum(0)
        self.v_min_slider.setMaximum(255)
        self.v_min_slider.setValue(100)
        detection_layout.addWidget(self.v_min_slider, 2, 1)
        self.v_min_label = QLabel("100")
        detection_layout.addWidget(self.v_min_label, 2, 2)
        self.v_min_slider.valueChanged.connect(lambda v: self.v_min_label.setText(str(v)))

        # HSV upper limits
        detection_layout.addWidget(QLabel("H Upper:"), 0, 3)
        self.h_max_slider = QSlider(Qt.Horizontal)
        self.h_max_slider.setMinimum(0)
        self.h_max_slider.setMaximum(179)
        self.h_max_slider.setValue(10)
        detection_layout.addWidget(self.h_max_slider, 0, 4)
        self.h_max_label = QLabel("10")
        detection_layout.addWidget(self.h_max_label, 0, 5)
        self.h_max_slider.valueChanged.connect(lambda v: self.h_max_label.setText(str(v)))

        detection_layout.addWidget(QLabel("S Upper:"), 1, 3)
        self.s_max_slider = QSlider(Qt.Horizontal)
        self.s_max_slider.setMinimum(0)
        self.s_max_slider.setMaximum(255)
        self.s_max_slider.setValue(255)
        detection_layout.addWidget(self.s_max_slider, 1, 4)
        self.s_max_label = QLabel("255")
        detection_layout.addWidget(self.s_max_label, 1, 5)
        self.s_max_slider.valueChanged.connect(lambda v: self.s_max_label.setText(str(v)))

        detection_layout.addWidget(QLabel("V Upper:"), 2, 3)
        self.v_max_slider = QSlider(Qt.Horizontal)
        self.v_max_slider.setMinimum(0)
        self.v_max_slider.setMaximum(255)
        self.v_max_slider.setValue(255)
        detection_layout.addWidget(self.v_max_slider, 2, 4)
        self.v_max_label = QLabel("255")
        detection_layout.addWidget(self.v_max_label, 2, 5)
        self.v_max_slider.valueChanged.connect(lambda v: self.v_max_label.setText(str(v)))

        layout.addWidget(detection_group)

        # Video display
        video_group = QGroupBox("Camera View")
        video_layout = QVBoxLayout(video_group)

        self.camera_label = QLabel("Camera not started")
        self.camera_label.setAlignment(Qt.AlignCenter)
        self.camera_label.setMinimumSize(640, 480)
        self.camera_label.setStyleSheet("QLabel { background-color: black; color: white; }")
        video_layout.addWidget(self.camera_label)

        # Detection info
        self.detection_info = QLabel("Red points detected: 0")
        self.detection_info.setAlignment(Qt.AlignCenter)
        video_layout.addWidget(self.detection_info)

        layout.addWidget(video_group)

        return tab

    def start_camera(self):
        """Start camera"""
        camera_id = self.camera_id_spin.value()
        self.camera = cv2.VideoCapture(camera_id)

        if self.camera.isOpened():
            self.is_camera_running = True
            self.camera_timer.start(30)  # Update every 30ms (approximately 33 FPS)
            self.btn_start_camera.setEnabled(False)
            self.btn_stop_camera.setEnabled(True)
            self.log_message(f"Camera {camera_id} started")
        else:
            QMessageBox.warning(self, "Error", f"Cannot open camera {camera_id}")
            self.log_message(f"Cannot open camera {camera_id}")

    def stop_camera(self):
        """Stop camera"""
        self.is_camera_running = False
        self.camera_timer.stop()

        if self.camera:
            self.camera.release()
            self.camera = None

        self.camera_label.setText("Camera not started")
        self.btn_start_camera.setEnabled(True)
        self.btn_stop_camera.setEnabled(False)
        self.log_message("Camera closed")

    def update_camera_frame(self):
        """Update camera frame"""
        if not self.is_camera_running or not self.camera:
            return

        ret, frame = self.camera.read()
        if not ret:
            return

        # Convert to HSV color space
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Get HSV thresholds
        lower_red = np.array([self.h_min_slider.value(),
                             self.s_min_slider.value(),
                             self.v_min_slider.value()])
        upper_red = np.array([self.h_max_slider.value(),
                             self.s_max_slider.value(),
                             self.v_max_slider.value()])

        # Create red mask
        mask = cv2.inRange(hsv, lower_red, upper_red)

        # Morphological operations to remove noise
        kernel = np.ones((5,5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Draw detected red points
        red_dots = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 100:  # Filter small areas
                # Calculate center point
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    red_dots.append((cx, cy))

                    # Draw circle and center point
                    cv2.circle(frame, (cx, cy), 10, (0, 255, 0), 2)
                    cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)
                    cv2.putText(frame, f"({cx},{cy})", (cx+15, cy),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Update detection info
        self.detection_info.setText(f"Red points detected: {len(red_dots)}")

        # Convert to Qt format for display
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = frame.shape
        bytes_per_line = ch * w
        qt_image = QImage(frame.data, w, h, bytes_per_line, QImage.Format_RGB888)

        # Scale to fit label size
        scaled_pixmap = QPixmap.fromImage(qt_image).scaled(
            self.camera_label.width(),
            self.camera_label.height(),
            Qt.KeepAspectRatio
        )
        self.camera_label.setPixmap(scaled_pixmap)

def main():
    app = QApplication(sys.argv)

    # Set application style
    app.setStyle('Fusion')

    # Set font for proper text display
    try:
        import matplotlib
        matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS', 'DejaVu Sans']
        matplotlib.rcParams['axes.unicode_minus'] = False
    except:
        pass

    # Create main window
    window = IntegratedRobotController()
    window.show()

    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
