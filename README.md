# traffic_light_detection

ROS 2 Humble package nhan dien trang thai den tin hieu giao thong (RED / YELLOW / GREEN) bang YOLOv8 + bo loc mau HSV, ket hop du lieu V2I cho xe tu hanh.

## Topics
- Subscribe:
  - /camera/image_raw (sensor_msgs/msg/Image) - anh camera tu C2-03
  - /traffic_light/state (std_msgs/msg/String) - trang thai V2I tu C2-05
- Publish:
  - /traffic_light/detected (std_msgs/msg/String) - ket qua dau ra cho C2-10
  - /traffic_light/debug_image (sensor_msgs/msg/Image) - anh debug kem HUD

## Build

    cd ~/ros2_ws
    colcon build --packages-select traffic_light_detection
    source install/setup.bash

## Run

    ros2 run traffic_light_detection traffic_light_node --ros-args -p model_path:=$HOME/ros2_ws/src/traffic_light_detection/weights/best.pt -p target_class_id:=-1
