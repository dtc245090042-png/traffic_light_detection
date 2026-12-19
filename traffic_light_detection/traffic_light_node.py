import cv2
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from ultralytics import YOLO

from traffic_light_detection.hsv_classifier import classify_color_hsv

VALID_STATES = ('RED', 'YELLOW', 'GREEN')
SAFETY_PRIORITY = {'RED': 3, 'YELLOW': 2, 'GREEN': 1, 'UNKNOWN': 0}

DRAW_COLORS = {
    'RED': (0, 0, 255),
    'YELLOW': (0, 255, 255),
    'GREEN': (0, 255, 0),
    'UNKNOWN': (200, 200, 200),
}

def fuse_states(vision_state: str, v2i_state: str, v2i_fresh: bool):
    v_state = vision_state if vision_state in VALID_STATES else 'UNKNOWN'
    r_state = v2i_state if v2i_state in VALID_STATES else 'UNKNOWN'

    if not v2i_fresh or r_state == 'UNKNOWN':
        return v_state, 'VISION_ONLY'

    if v_state == 'UNKNOWN':
        return r_state, 'V2I_FALLBACK'

    if v_state == r_state:
        return v_state, 'AGREE'

    safer_state = max((v_state, r_state), key=lambda s: SAFETY_PRIORITY[s])
    return safer_state, 'CONFLICT_SAFE'

class TrafficLightNode(Node):
    def __init__(self):
        super().__init__('traffic_light_node')

        self.declare_parameter('model_path', 'yolov8n.pt')
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('v2i_topic', '/traffic_light/state')
        self.declare_parameter('state_topic', '/traffic_light/detected')
        self.declare_parameter('debug_image_topic', '/traffic_light/debug_image')
        self.declare_parameter('conf_threshold', 0.35)
        self.declare_parameter('target_class_id', 9)
        self.declare_parameter('hsv_min_ratio', 0.05)
        self.declare_parameter('v2i_timeout_sec', 1.0)

        self.model_path = str(self.get_parameter('model_path').value)
        image_topic = str(self.get_parameter('image_topic').value)
        v2i_topic = str(self.get_parameter('v2i_topic').value)
        state_topic = str(self.get_parameter('state_topic').value)
        debug_image_topic = str(self.get_parameter('debug_image_topic').value)
        self.conf_threshold = float(self.get_parameter('conf_threshold').value)
        self.target_class_id = int(self.get_parameter('target_class_id').value)
        self.hsv_min_ratio = float(self.get_parameter('hsv_min_ratio').value)
        self.v2i_timeout_sec = float(self.get_parameter('v2i_timeout_sec').value)

        self.bridge = CvBridge()
        self.latest_v2i_state = 'UNKNOWN'
        self.latest_v2i_time = None

        self.get_logger().info(f'Dang nap model YOLO: {self.model_path}')
        self.model = YOLO(self.model_path)

        self.image_sub = self.create_subscription(
            Image, image_topic, self.image_callback, 10
        )
        self.v2i_sub = self.create_subscription(
            String, v2i_topic, self.v2i_callback, 10
        )
        self.state_pub = self.create_publisher(String, state_topic, 10)
        self.debug_pub = self.create_publisher(Image, debug_image_topic, 10)

        self.get_logger().info(
            f'traffic_light_node san sang | image={image_topic} | v2i={v2i_topic}'
        )

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def v2i_callback(self, msg: String):
        state = msg.data.strip().upper()
        if state in VALID_STATES:
            self.latest_v2i_state = state
            self.latest_v2i_time = self._now_sec()
        else:
            self.latest_v2i_state = 'UNKNOWN'
            self.latest_v2i_time = None

    def _is_v2i_fresh(self) -> bool:
        if self.latest_v2i_time is None:
            return False
        elapsed = self._now_sec() - self.latest_v2i_time
        return 0.0 <= elapsed <= self.v2i_timeout_sec

    def image_callback(self, msg: Image):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except CvBridgeError as exc:
            self.get_logger().error(f'Loi chuyen doi anh cv_bridge: {exc}')
            return

        if frame is None or frame.size == 0:
            return

        annotated = frame.copy()
        img_h, img_w = frame.shape[:2]

        classes_arg = [self.target_class_id] if self.target_class_id >= 0 else None
        results = self.model.predict(
            frame,
            conf=self.conf_threshold,
            classes=classes_arg,
            verbose=False,
        )

        vision_state = 'UNKNOWN'
        best_area = -1.0
        best_info = None

        boxes = results[0].boxes if results else None
        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])

                ix1 = max(0, min(img_w - 1, int(x1)))
                iy1 = max(0, min(img_h - 1, int(y1)))
                ix2 = max(0, min(img_w, int(x2)))
                iy2 = max(0, min(img_h, int(y2)))
                if ix2 <= ix1 or iy2 <= iy1:
                    continue

                roi = frame[iy1:iy2, ix1:ix2]
                color_name, color_ratio = classify_color_hsv(
                    roi, min_ratio=self.hsv_min_ratio
                )

                draw_bgr = DRAW_COLORS.get(color_name, DRAW_COLORS['UNKNOWN'])
                cv2.rectangle(annotated, (ix1, iy1), (ix2, iy2), draw_bgr, 2)
                label = f'{color_name} {conf:.2f} (HSV {color_ratio:.2f})'
                text_y = iy1 - 8 if iy1 > 20 else iy2 + 18
                cv2.putText(
                    annotated,
                    label,
                    (ix1, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    draw_bgr,
                    2,
                    cv2.LINE_AA,
                )

                area = float((ix2 - ix1) * (iy2 - iy1))
                if area > best_area:
                    best_area = area
                    best_info = (color_name, conf, color_ratio)

        if best_info is not None:
            vision_state = best_info[0]

        v2i_fresh = self._is_v2i_fresh()
        v2i_state = self.latest_v2i_state if v2i_fresh else 'UNKNOWN'
        final_state, source = fuse_states(vision_state, v2i_state, v2i_fresh)

        state_msg = String()
        state_msg.data = final_state
        self.state_pub.publish(state_msg)

        hud_color = DRAW_COLORS.get(final_state, DRAW_COLORS['UNKNOWN'])
        hud_text = (
            f'FINAL: {final_state} [{source}] | '
            f'VIS: {vision_state} | V2I: {v2i_state}'
        )
        cv2.putText(
            annotated,
            hud_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            hud_color,
            2,
            cv2.LINE_AA,
        )

        try:
            out_msg = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
            out_msg.header = msg.header
            self.debug_pub.publish(out_msg)
        except CvBridgeError as exc:
            self.get_logger().error(f'Loi dong goi anh debug: {exc}')

def main(args=None):
    rclpy.init(args=args)
    node = TrafficLightNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()
