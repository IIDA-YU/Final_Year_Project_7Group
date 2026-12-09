"""自律探索でPower Cubeを発見・回収し、余剰キューブを避けながら空きCozmoへ即共有してGoalへ運ぶ統合制御。"""

from dataclasses import replace
from math import atan2, ceil, cos, degrees, dist, hypot, radians, sin
import random
from time import monotonic

from pycozmo.robot import MAX_LIFT_HEIGHT, MIN_LIFT_HEIGHT

from algorithm.mapped_driving import (
    CAMERA_FORWARD_MM,
    CARRY_EDGE_MARGIN_MM,
    CARRY_OFFSET_MM,
    FOCAL_LENGTH_PX,
    LIFT_TOLERANCE_MM,
    MIN_PROGRESS_MM,
    MIN_SENSOR_CLEARANCE_MM,
    PROGRESS_CHECK_SECONDS,
    STOP_MARGIN_MM,
    TURN_MARGIN_MM,
    _VisionPause,
    _ahead,
    _carry_pose_is_clear,
    _carry_turn_is_clear,
    _cube_positions,
    _wait_for_vision,
    acquire_and_pickup_cube,
    cube_box_proximity,
    deliver_cube_at_goal,
    drop_cube_in_place,
)
from algorithm.mapping.corner_calibration import calibrate_at_corner, corner_start_pose
from algorithm.mapping.drive_limits import rotate_point
from algorithm.mapping.drive_map import PAWN_MERGE_DISTANCE_MM, POWER_CUBE_SIDE_MM
from algorithm.pawn_avoidance import (
    FRONT_MM,
    HALF_WIDTH_MM,
    PAWN_CLEARANCE_MM,
    REAR_MM,
    TURN_CENTER_BACK_MM,
    blocking_pawn,
    pawn_clearance,
)
from algorithm.pawn_confirmation import PawnConfirmation
from algorithm.table_roaming import (
    angle_difference,
    drive_in_background,
    turn_in_place,
    wait_for_braking,
)
from camera.pawn_detection import (
    MAX_FRAME_AGE_SECONDS,
    PAWN_RADIUS_MM,
    PAWN_VIEW_HEAD_ANGLE_RAD,
)


# 走行速度・歩幅（探索と遠距離接近は速く、近距離接近は慎重に）
ROAM_SPEED_MMPS = 55.0
ROAM_STEP_DISTANCE_MM = 90.0
FORWARD_SPEED_MMPS = 42.0
FAR_APPROACH_SPEED_MMPS = 48.0
FAR_APPROACH_STEP_MM = 65.0
FAR_APPROACH_SWITCH_MM = 300.0
PICKUP_APPROACH_SPEED_MMPS = 26.0
PICKUP_APPROACH_STEP_MM = 28.0
CARRY_FORWARD_SPEED_MMPS = 30.0
ESCAPE_SPEED_MMPS = 28.0
ESCAPE_DISTANCE_MM = 60.0
ESCAPE_TIMEOUT_SECONDS = 3.0
MAX_CONSECUTIVE_ESCAPES = 4
STEP_DISTANCE_MM = 48.0
EDGE_STOP_MARGIN_MM = 18.0
MIN_STEP_TRAVEL_MM = EDGE_STOP_MARGIN_MM + 13.0
RELAXED_MIN_TRAVEL_MM = EDGE_STOP_MARGIN_MM + 3.0
GOAL_RADIUS_MM = 55.0
ROAM_ARRIVAL_RADIUS_MM = 75.0
ROAM_WAYPOINT_TIMEOUT_SEC = 14.0
ROAM_EDGE_EXTRA_MM = 25.0
PICKUP_HANDOFF_RADIUS_MM = 210.0
DELIVERY_HANDOFF_RADIUS_MM = 130.0
FLANK_ARRIVAL_RADIUS_MM = 42.0
CARRY_DETOUR_ARRIVAL_MM = 45.0
PAWN_CUBE_MIN_SEP_MM = 68.0  # ポーンとCubeがこれ未満だと持ち上げ時に接触するためスキップ

# その場360°スキャン設定（画角約55°なので55°刻み×7視点で全周カバー）
SCAN_STEP_DEG = 55.0
SCAN_MAX_STEPS = 7
SCAN_TURN_SPEED = 38.0
SCAN_FRAME_TIMEOUT_SEC = 0.85
SCAN_MIN_FRAMES = 2
SCAN_EDGE_SKIP_MM = 75.0  # 机の縁のすぐそばを向いている角度だけスキップ

# 運搬中はリフトを最上部へ上げ、ヘッドを-14°にしてキューブの下から前方を広く見渡す
CARRY_HEAD_ANGLE_RAD = radians(-14.0)
CARRY_LIFT_RAISE_TIMEOUT_SEC = 1.8
CARRY_LIFT_HOLD_INTERVAL_SEC = 0.5
CARRY_LIFT_REHOLD_DIFF_MM = 3.0
CARRY_LIFT_DROP_TOLERANCE_MM = 38.0
CARRY_FRESH_FRAME_TIMEOUT_SEC = 0.45

# 運搬中の実サイズ（保持キューブの角の突き出し込み）と、キューブ自体の半径を見込んだ回避距離
CARRY_FRONT_MM = 86.0
CARRY_HALF_WIDTH_MM = 35.0
CUBE_AVOID_CLEARANCE_MM = 56.0
CUBE_CLOSE_CLEARANCE_MM = 38.0
CARRY_CUBE_CLOSE_EXTRA_MM = 10.0  # 運搬中は 48mm 未満で退避（空荷時は 38mm 未満で退避）

# 遠距離Cube検知・複数Cube回避＆協調分担パラメータ
MAX_CUBE_DETECT_DIST_MM = 850.0
CUBE_TABLE_OUTSIDE_TOLERANCE_MM = 80.0
DISTINCT_CUBE_MIN_DIST_MM = 95.0    # 同一キューブの二重枠を別個体と誤認しない最小間隔
EXTRA_CUBE_SEP_FROM_TARGET_MM = 110.0
EXTRA_CUBE_CONFIRM_WINDOW_SEC = 1.5
CARRY_CUBE_MIN_DIST_MM = 65.0       # 至近距離の2個目を絶対に捨てない下限距離
CARRY_CUBE_MAX_DIST_MM = 650.0
CARRY_HELD_TOP_RATIO = 0.03         # 画面最上端に張り付く保持キューブ底面の除外基準
CARRY_HELD_MAX_BOTTOM_RATIO = 0.36
CARRY_HORIZON_BOTTOM_RATIO = 0.28   # 水平線より上だけに収まる枠は机上ではないため除外
CARRY_CUBE_MAX_ASPECT_RATIO = 2.6
GOAL_CUBE_IGNORE_RADIUS_MM = 105.0  # 設置済みキューブのみ除外し、近くの別キューブは拾う
FAILED_CUBE_IGNORE_RADIUS_MM = 90.0
FAILED_CUBE_COOLDOWN_SEC = 60.0
AVOID_CUBE_TTL_SEC = 120.0
DELIVERED_CUBE_AVOID_TTL_SEC = 180.0
POST_DELIVERY_COOLDOWN_SEC = 0.5
SPOT_CONFIRM_TIMEOUT_SEC = 0.85
PICKUP_TRACK_MATCH_MM = 260.0
# 0 = ゴール設置後に角へ戻らずそのまま探索継続（2や3にするとN回ごとに自動補正）
CALIBRATE_EVERY_N_DELIVERIES = 0
EXPLORATION_RATE = 0.12
PAWN_PLAN_EXTRA_MM = 6.0
OBSTACLE_MARK_RADIUS_MM = 38.0
MAX_ALT_TURN_DEG = 220.0


def drive_with_pheromones(robot, drive_map, pheromone_field, *, pawn_camera=None):
    def drive(robot, read):
        try:
            _navigate(
                robot,
                read,
                drive_map,
                pheromone_field,
                pawn_camera=pawn_camera,
            )
        except RuntimeError:
            drive_map.set_status("Stopped. See terminal for details")
            raise
        finally:
            pheromone_field.set_worker_state(is_idle=False, active_cube=None)
            drive_map.pause()

    return drive_in_background(robot, drive)


def _navigate(robot, read, drive_map, pheromone_field, *, pawn_camera=None):
    table = drive_map.table
    inset = MIN_SENSOR_CLEARANCE_MM + drive_map.sensor_forward_mm + TURN_MARGIN_MM
    default_corner_pos, front_heading, _, _, _ = corner_start_pose(
        table, inset, drive_map.sensor_forward_mm
    )
    home_pos = default_corner_pos
    patrol_points = _build_patrol_points(table, inset)

    tx = 0.0
    ty = 0.0
    rotation = 0.0
    initialized = False
    initial_raw_pos = None
    last_frame = None
    vision_enabled = False
    pose_frame = None
    confirmation = PawnConfirmation()
    carrying = False
    carry_height = None
    last_lift_hold_at = 0.0

    def stop_wheels():
        if carrying:
            robot.drive_wheels(0.0, 0.0)
        else:
            robot.stop_all_motors()

    def align_position(position):
        rx, ry = rotate_point(position, rotation)
        return rx + tx, ry + ty

    def adjust_map_transform(*, dx=0.0, dy=0.0, d_rot=0.0, pivot_mapped=None):
        nonlocal tx, ty, rotation
        if abs(d_rot) > 1e-6:
            if pivot_mapped is not None:
                px, py = pivot_mapped
                rx, ry = rotate_point((tx - px, ty - py), d_rot)
                tx = px + rx
                ty = py + ry
            rotation += d_rot
        tx += dx
        ty += dy

    def vision_ready():
        if carrying:
            return True
        return not vision_enabled or (
            last_frame is not None
            and monotonic() - last_frame.received_at <= MAX_FRAME_AGE_SECONDS
            and not confirmation.waiting
        )

    def on_vision_stop():
        if not carrying:
            confirmation.stopped(monotonic())

    def _init_from_state(state):
        nonlocal tx, ty, rotation, initialized, initial_raw_pos, pose_frame
        initial_raw_pos = state.position
        rotation = front_heading - state.heading_deg
        rx, ry = rotate_point(state.position, rotation)
        tx = default_corner_pos[0] - rx
        ty = default_corner_pos[1] - ry
        pose_frame = state.pose_frame
        initialized = True

    def read_for_calibration():
        """3点タッチ補正中用の状態読み取り（段差は例外にせずMeasurementMotionへ渡す）。"""
        state = read()
        if not initialized:
            _init_from_state(state)

        position = align_position(state.position)
        heading = state.heading_deg + rotation
        drive_map.record_pose(position, heading)
        return replace(state, position=position, heading_deg=heading)

    def read_for_cube(*, check_pawns=True):
        """キューブ探索・持ち上げ・精密設置中の状態読み取り（ポーンと別キューブへの接触も監視）。"""
        state = read()
        if not initialized:
            _init_from_state(state)

        position = align_position(state.position)
        heading = state.heading_deg + rotation
        drive_map.record_pose(position, heading)

        if state.cliff_detected:
            drive_map.record_cliff(position, heading)
            raise RuntimeError(
                "キューブ操作中に段差を検知しました。マップとCozmoの位置を確認してください。"
            )
        if not drive_map.cube_frame()[0]:
            raise RuntimeError("キューブ操作中にカメラがOFFになりました。")
        sensor = drive_map.sensor_position(position, heading)
        if min(table.clearances(sensor)) <= MIN_SENSOR_CLEARANCE_MM + STOP_MARGIN_MM:
            raise RuntimeError(
                "センサーが机の端に近づきすぎました。マップとCozmoの位置を確認してください。"
            )
        if check_pawns:
            for pawn in drive_map.pawn_positions():
                if pawn_clearance(position, heading, pawn) <= PAWN_CLEARANCE_MM - 2.0:
                    raise RuntimeError(
                        "キューブ接近中にポーンへ近づきすぎたため一時中断します。"
                    )
            for other_cube in current_avoid_cubes(ignore_near=active_pickup):
                if (
                    _obstacle_clearance(
                        position, heading, other_cube, carrying=False
                    )
                    <= CUBE_CLOSE_CLEARANCE_MM - 2.0
                ):
                    raise RuntimeError(
                        "キューブ接近中に別のキューブへ近づきすぎたため一時中断します。"
                    )
        return replace(state, position=position, heading_deg=heading)

    def flush_vision_after_special_action(
        *, restore_pawn_head=True, head_angle_rad=None, wait_head=False
    ):
        """補正・キューブ操作中に溜まったフレームを捨て、ヘッド角を整える。"""
        nonlocal last_frame, vision_enabled
        confirmation.cancel()
        target_head = (
            head_angle_rad
            if head_angle_rad is not None
            else (PAWN_VIEW_HEAD_ANGLE_RAD if restore_pawn_head and pawn_camera is not None else None)
        )
        if target_head is not None:
            robot.set_head_angle(target_head)
            if wait_head:
                head_deadline = monotonic() + 0.6
                while monotonic() < head_deadline:
                    read_for_calibration()
                    if abs(robot.head_angle.radians - target_head) <= radians(2.5):
                        break
        if pawn_camera is not None:
            vision_enabled, frames = pawn_camera.read_frames()
            if vision_enabled and frames:
                for frame in frames:
                    if frame.pose_frame == pose_frame:
                        last_frame = frame
            elif not vision_enabled:
                last_frame = None

    def prepare_carry_posture(cur_state, picked_height):
        """運搬時の視界確保のためリフトを最上部へ上げ直し、ヘッドを下向きにする。"""
        nonlocal last_lift_hold_at
        robot.set_lift_height(MAX_LIFT_HEIGHT.mm)
        deadline = monotonic() + CARRY_LIFT_RAISE_TIMEOUT_SEC
        while monotonic() < deadline:
            cur_state = read_for_cube(check_pawns=False)
            if abs(robot.lift_position.height.mm - MAX_LIFT_HEIGHT.mm) <= LIFT_TOLERANCE_MM:
                break
        flush_vision_after_special_action(
            restore_pawn_head=False, head_angle_rad=CARRY_HEAD_ANGLE_RAD, wait_head=True
        )
        settle_until = monotonic() + 0.25
        while monotonic() < settle_until:
            cur_state = read_for_cube(check_pawns=False)
        final_height = min(MAX_LIFT_HEIGHT.mm, robot.lift_position.height.mm)
        last_lift_hold_at = monotonic()
        return cur_state, final_height

    def read_aligned():
        nonlocal vision_enabled, last_frame, last_lift_hold_at
        state = read()
        if not initialized:
            _init_from_state(state)

        position = align_position(state.position)
        heading = state.heading_deg + rotation
        drive_map.record_pose(position, heading)

        if state.cliff_detected:
            drive_map.record_cliff(position, heading)
            raise RuntimeError(
                "走行中に段差を検知しました。マップとCozmoの位置を確認してください。"
            )

        sensor = drive_map.sensor_position(position, heading)
        if min(table.clearances(sensor)) <= MIN_SENSOR_CLEARANCE_MM + STOP_MARGIN_MM:
            raise RuntimeError(
                "センサーが机の端に近づきすぎました。マップとCozmoの位置を確認してください。"
            )

        if carrying and carry_height is not None:
            if not _carry_pose_is_clear(table, inset, position, heading):
                raise RuntimeError("運搬中に機体またはキューブが机の端に近づきすぎました。")
            current_lift = robot.lift_position.height.mm
            now_lift = monotonic()
            if (
                current_lift < carry_height - CARRY_LIFT_REHOLD_DIFF_MM
                and now_lift - last_lift_hold_at >= CARRY_LIFT_HOLD_INTERVAL_SEC
            ):
                robot.set_lift_height(carry_height)
                last_lift_hold_at = now_lift
            if current_lift < carry_height - CARRY_LIFT_DROP_TOLERANCE_MM:
                raise RuntimeError(
                    "運搬中にリフトの高さが下がったため停止しました。"
                    f" (現在={current_lift:.1f}mm / 基準={carry_height:.1f}mm)"
                )

        pawns = drive_map.pawn_positions()

        if pawn_camera is not None:
            vision_enabled, frames = pawn_camera.read_frames()
            if carrying:
                confirmation.cancel()
                return replace(state, position=position, heading_deg=heading)

            now = monotonic()
            confirmation.expire(now)
            if not vision_enabled:
                last_frame = None
                confirmation.cancel()
            for frame in frames:
                if frame.pose_frame != pose_frame:
                    continue
                last_frame = frame
                if (
                    not confirmation.waiting
                    and now - frame.received_at > MAX_FRAME_AGE_SECONDS
                ):
                    continue
                points = []
                for raw_point in frame.positions:
                    point = align_position(raw_point)
                    if min(table.clearances(point)) >= -PAWN_RADIUS_MM and all(
                        dist(point, known) > PAWN_MERGE_DISTANCE_MM
                        for known in pawns
                    ):
                        points.append(point)
                points.sort(key=lambda point: dist(point, position))
                confirmed = confirmation.observe(points, frame.received_at, now)
                if confirmed:
                    drive_map.record_pawns(confirmed)
                    for px, py in confirmed:
                        pheromone_field.mark_obstacle(
                            px, py, radius_mm=OBSTACLE_MARK_RADIUS_MM
                        )
                    pawns = drive_map.pawn_positions()

        return replace(state, position=position, heading_deg=heading)

    def read_turn():
        state = read_aligned()
        if not vision_ready():
            raise _VisionPause(state)
        return state

    # --- 起動前：動き出す前に角の3点タッチで現在地・角度を合わせ、自律探索を開始 ---
    drive_map.set_status("Calibrating at table corner...")
    calibrated_home = calibrate_at_corner(
        robot,
        read_for_calibration,
        adjust_map_transform,
        drive_map,
        inset,
        get_target_pos=lambda: (
            align_position(initial_raw_pos)
            if initial_raw_pos is not None
            else default_corner_pos
        ),
        pawns=(),
        initial=True,
    )
    if calibrated_home is not None:
        home_pos = calibrated_home

    flush_vision_after_special_action(restore_pawn_head=True, wait_head=True)
    state = read_aligned()
    drive_map.unlock_route()
    drive_map.clear_cube_point("Start")

    # phase: "roam" | "to_pickup" | "to_goal" | "to_home"
    phase = "roam"
    active_pickup = None
    active_goal = None
    flank_waypoint = None
    carry_detour = None
    roam_target = None
    roam_deadline = 0.0
    patrol_index = 0
    need_scan = True
    visited_roam_cells = []
    failed_cubes = []          # [(point, expire_at)]
    avoid_cubes = []           # [(point, expire_at)] 2個目以降のキューブ回避リスト
    extra_cube_sightings = []  # [(point, seen_at)] 走行中の2フレーム連続確認用
    deliveries_since_cal = 0
    cube_detect_resume_at = 0.0
    no_goal_log_at = 0.0
    path_history = [state.position]
    recent_cells = []
    home_parked = False
    consecutive_escapes = 0

    def get_current_goal():
        return drive_map.get_cube_points().get("Goal") or pheromone_field.get_goal()

    def prune_cube_lists(now):
        failed_cubes[:] = [(pt, exp) for pt, exp in failed_cubes if now < exp]
        avoid_cubes[:] = [(pt, exp) for pt, exp in avoid_cubes if now < exp]
        extra_cube_sightings[:] = [
            (pt, seen_at)
            for pt, seen_at in extra_cube_sightings
            if now - seen_at <= EXTRA_CUBE_CONFIRM_WINDOW_SEC
        ]

    def sync_worker_state(cur_state, *, returning_home_flag=False):
        goal_ready = get_current_goal() is not None
        is_idle = (
            phase == "roam"
            and not carrying
            and not home_parked
            and not returning_home_flag
            and goal_ready
        )
        pheromone_field.set_worker_state(
            is_idle=is_idle,
            pos=cur_state.position,
            active_cube=active_pickup if phase == "to_pickup" else None,
            failed_cubes=[pt for pt, _ in failed_cubes],
        )

    def register_avoid_cube(point, ttl=AVOID_CUBE_TTL_SEC):
        now = monotonic()
        prune_cube_lists(now)
        for i, (pt, _) in enumerate(avoid_cubes):
            if dist(pt, point) <= 75.0:
                avoid_cubes[i] = (point, max(avoid_cubes[i][1], now + ttl))
                return False
        avoid_cubes.append((point, now + ttl))
        return True

    def remove_avoid_cube_near(point, radius=85.0):
        if point is None:
            return
        avoid_cubes[:] = [
            (pt, exp) for pt, exp in avoid_cubes if dist(pt, point) > radius
        ]

    def mark_failed_cube(point):
        failed_cubes.append((point, monotonic() + FAILED_CUBE_COOLDOWN_SEC))
        register_avoid_cube(point, ttl=FAILED_CUBE_COOLDOWN_SEC)
        pheromone_field.remove_shared_cube_near(point)

    def current_avoid_cubes(*, ignore_near=None):
        now = monotonic()
        prune_cube_lists(now)
        pts = []
        for pt, _ in avoid_cubes:
            if ignore_near is not None and dist(pt, ignore_near) <= 100.0:
                continue
            pts.append(pt)
        return tuple(pts)

    def latest_cube_frame(*, min_frame_at=0.0):
        now = monotonic()
        cam_on, frame = drive_map.cube_frame()
        if not cam_on or frame is None:
            return None
        if frame.received_at < max(min_frame_at, now - 1.2):
            return None
        return frame

    def wait_fresh_cube_frame(cur_state, *, timeout=CARRY_FRESH_FRAME_TIMEOUT_SEC):
        """停止状態（旋回直後など）で新しいカメラフレームが1枚届くまで待つ。"""
        cam_on, _ = drive_map.cube_frame()
        if not cam_on:
            return cur_state, None
        started = monotonic()
        deadline = started + timeout
        while monotonic() < deadline:
            cur_state = read_aligned()
            frame = latest_cube_frame(min_frame_at=started)
            if frame is not None:
                return cur_state, frame
        return cur_state, latest_cube_frame()

    def has_unconfirmed_pawn_visible():
        """最新カメラフレームに未登録のポーン候補が映っている、または確認中ならTrue。"""
        if carrying:
            return False
        if confirmation.waiting:
            return True
        if last_frame is None or monotonic() - last_frame.received_at > 0.8:
            return False
        known = drive_map.pawn_positions()
        for raw_pt in last_frame.positions:
            pt = align_position(raw_pt)
            if min(table.clearances(pt)) >= -PAWN_RADIUS_MM and all(
                dist(pt, k) > PAWN_MERGE_DISTANCE_MM for k in known
            ):
                return True
        return False

    def detect_cubes_in_frame(
        cur_state, frame, *, only_free=True, allow_clipped=True
    ):
        """フレーム内のPower Cube座標（画面端の見切れ枠も含む）をクラスタリングして近い順で返す。"""
        if frame is None or not frame.boxes:
            return []
        now = monotonic()
        if only_free and now < cube_detect_resume_at:
            return []

        prune_cube_lists(now)
        goal_pt = get_current_goal()
        width, height = frame.size
        candidates = []

        full_boxes = []
        clipped_boxes = []
        for box in frame.boxes:
            x1, y1, x2, y2 = box
            if y2 - y1 < height / 60.0 or x2 - x1 < 4.0:
                continue
            if 1 < x1 < x2 < width - 1 and 1 < y1 < y2 < height - 1:
                full_boxes.append(box)
            elif allow_clipped:
                clipped_boxes.append(box)

        raw_points = list(
            _cube_positions(cur_state, width, height, full_boxes, frame.pitch_rad)
        )
        for box in clipped_boxes:
            est = _estimate_clipped_cube_point(cur_state, width, height, box, frame.pitch_rad)
            if est is not None:
                raw_points.append(est)

        for raw_pt in raw_points:
            if min(table.clearances(raw_pt)) < -CUBE_TABLE_OUTSIDE_TOLERANCE_MM:
                continue
            pt = _clamp_inside_table(raw_pt, table, margin=25.0)
            d = dist(cur_state.position, pt)
            if d > MAX_CUBE_DETECT_DIST_MM:
                continue
            if only_free:
                if (
                    goal_pt is not None
                    and dist(pt, goal_pt) <= GOAL_CUBE_IGNORE_RADIUS_MM
                ):
                    continue
                if any(
                    dist(pt, fpt) <= FAILED_CUBE_IGNORE_RADIUS_MM
                    for fpt, _ in failed_cubes
                ):
                    continue
            candidates.append(pt)

        clustered = _cluster_cube_points(candidates, DISTINCT_CUBE_MIN_DIST_MM)
        clustered.sort(key=lambda pt: dist(cur_state.position, pt))
        return clustered

    def detect_carry_extra_cubes(cur_state, frame):
        """
        運搬中に保持キューブ底面の誤検知だけを除き、前方に映った別キューブを
        至近距離・見切れ枠も含めてすべて返す。
        戻り値: (座標確定した共有＆回避対象リスト, 至近距離で見切れた回避専用点リスト)
        """
        if frame is None or not frame.boxes:
            return [], []
        width, height = frame.size
        goal_pt = get_current_goal()
        full_boxes = []
        clipped_avoid_pts = []

        for box in frame.boxes:
            x1, y1, x2, y2 = box
            box_w = x2 - x1
            box_h = y2 - y1
            if box_h < height / 50.0 or box_w < 4.0:
                continue
            # 水平線より上だけに収まる枠・画面最上端に張り付く保持キューブ底面だけ除外
            if y2 <= height * CARRY_HORIZON_BOTTOM_RATIO:
                continue
            if y1 <= height * CARRY_HELD_TOP_RATIO and y2 <= height * CARRY_HELD_MAX_BOTTOM_RATIO:
                continue
            if (box_w / box_h) > CARRY_CUBE_MAX_ASPECT_RATIO and y1 < height * 0.20:
                continue

            inside_frame = 1 < x1 < x2 < width - 1 and 1 < y1 < y2 < height - 1
            if inside_frame and box_h < height * 0.55:
                full_boxes.append(box)
            else:
                # 画面下端・左右端に見切れた、または至近距離で大きすぎる2個目も必ず座標推定する
                est = _estimate_clipped_cube_point(
                    cur_state, width, height, box, frame.pitch_rad
                )
                if est is None:
                    continue
                if min(table.clearances(est)) < -CUBE_TABLE_OUTSIDE_TOLERANCE_MM:
                    continue
                cand_pt = _clamp_inside_table(est, table, margin=25.0)
                d = dist(cur_state.position, cand_pt)
                if d > CARRY_CUBE_MAX_DIST_MM:
                    continue
                if goal_pt is not None and dist(cand_pt, goal_pt) <= GOAL_CUBE_IGNORE_RADIUS_MM:
                    continue
                clipped_avoid_pts.append(cand_pt)

        candidates = []
        if full_boxes:
            for raw_pt in _cube_positions(
                cur_state, width, height, full_boxes, frame.pitch_rad
            ):
                if min(table.clearances(raw_pt)) < -CUBE_TABLE_OUTSIDE_TOLERANCE_MM:
                    continue
                pt = _clamp_inside_table(raw_pt, table, margin=25.0)
                d = dist(cur_state.position, pt)
                if not (CARRY_CUBE_MIN_DIST_MM <= d <= CARRY_CUBE_MAX_DIST_MM):
                    continue
                if goal_pt is not None and dist(pt, goal_pt) <= GOAL_CUBE_IGNORE_RADIUS_MM:
                    continue
                candidates.append(pt)

        clustered = _cluster_cube_points(candidates, DISTINCT_CUBE_MIN_DIST_MM)
        clustered.sort(key=lambda pt: dist(cur_state.position, pt))
        clipped_clustered = _cluster_cube_points(
            clipped_avoid_pts, DISTINCT_CUBE_MIN_DIST_MM
        )
        clipped_clustered.sort(key=lambda pt: dist(cur_state.position, pt))
        return clustered, clipped_clustered

    def confirm_and_share_extra_cubes(points, *, dispatch=True):
        """走行中に見つけた別キューブを2フレーム連続確認してから空きCozmoへ共有する。"""
        if not points:
            return
        now = monotonic()
        prune_cube_lists(now)
        confirmed = []
        for pt in points:
            matched = [
                prev
                for prev, _ in extra_cube_sightings
                if dist(pt, prev) <= DISTINCT_CUBE_MIN_DIST_MM
            ]
            extra_cube_sightings.append((pt, now))
            if matched:
                avg_x = (pt[0] + matched[-1][0]) / 2.0
                avg_y = (pt[1] + matched[-1][1]) / 2.0
                confirmed.append((avg_x, avg_y))
        if confirmed:
            pheromone_field.report_extra_cubes(confirmed, dispatch=dispatch)

    def confirm_spotted_cube(cur_state):
        """停止状態で最新フレームを待ち、(運搬対象キューブ一覧, 近接フラグ, 下端見切れフラグ, 全候補)を返す。"""
        stopped_at = monotonic()
        deadline = stopped_at + SPOT_CONFIRM_TIMEOUT_SEC
        last_seen_at = stopped_at
        last_result = ([], False, False, [])
        frames_checked = 0

        while monotonic() < deadline:
            cur_state = read_aligned()
            if confirmation.waiting:
                return cur_state, [], False, False, []
            frame = latest_cube_frame(min_frame_at=last_seen_at)
            if frame is not None and frame.received_at > last_seen_at:
                last_seen_at = frame.received_at
                frames_checked += 1
                close_ahead, clipped_bottom = cube_box_proximity(frame)
                free_cands = detect_cubes_in_frame(
                    cur_state, frame, only_free=True, allow_clipped=True
                )
                all_cands = detect_cubes_in_frame(
                    cur_state, frame, only_free=False, allow_clipped=True
                )
                if free_cands:
                    return (
                        cur_state,
                        free_cands,
                        close_ahead,
                        clipped_bottom,
                        all_cands,
                    )
                last_result = (free_cands, close_ahead, clipped_bottom, all_cands)
                if frames_checked >= 2:
                    break
        return (cur_state, *last_result)

    def accept_delegated_cube_if_any(cur_state):
        """空き状態のとき、他機体から共有されたキューブ回収依頼があれば引き受けてTrueを返す。"""
        nonlocal phase, active_pickup, active_goal, flank_waypoint, carry_detour, need_scan
        nonlocal path_history, recent_cells, consecutive_escapes

        goal_pt = get_current_goal()
        if goal_pt is None:
            return False
        delegated = pheromone_field.claim_delegated_cube()
        if delegated is None:
            return False
        if any(
            dist(delegated, fpt) <= FAILED_CUBE_IGNORE_RADIUS_MM
            for fpt, _ in failed_cubes
        ):
            return False

        active_pickup = delegated
        active_goal = goal_pt
        flank_waypoint = None
        carry_detour = None
        need_scan = False
        drive_map.set_detected_cube(delegated)
        phase = "to_pickup"
        path_history = [cur_state.position]
        recent_cells.clear()
        consecutive_escapes = 0
        sync_worker_state(cur_state, returning_home_flag=False)
        drive_map.set_status("Peer cube assigned! Heading there...")
        print(
            f"🤝 他のCozmoから共有されたキューブ "
            f"(X={delegated[0]:.0f}, Y={delegated[1]:.0f} mm) を取りに向かいます！"
        )
        return True

    def scan_around_for_cube(cur_state):
        """その場で55°ずつ360°を見渡し、(見つけたキューブ一覧, 依頼受信フラグ)を返す。"""
        cam_on, _ = drive_map.cube_frame()
        if not cam_on or get_current_goal() is None:
            return cur_state, [], False
        if min(table.clearances(cur_state.position)) <= inset:
            return cur_state, [], False

        drive_map.set_status("Scanning 360 deg for Power Cube...")
        print("👀 その場で周囲を見渡して Power Cube を探します...")
        stop_wheels()
        cur_state = wait_for_braking(read_aligned)
        scan_dir = 1

        for step_idx in range(SCAN_MAX_STEPS):
            sync_worker_state(cur_state, returning_home_flag=False)
            if pheromone_field.is_return_home_requested():
                return cur_state, [], False
            if accept_delegated_cube_if_any(cur_state):
                return cur_state, [], True

            edge_dist = table.approaching_edge(
                cur_state.position, cur_state.heading_deg, inset_mm=0.0
            ).travel_mm
            if edge_dist >= SCAN_EDGE_SKIP_MM:
                pause_start = monotonic()
                last_seen_at = pause_start
                checked_frames = 0
                deadline = pause_start + SCAN_FRAME_TIMEOUT_SEC
                while monotonic() < deadline:
                    if pheromone_field.is_return_home_requested():
                        return cur_state, [], False
                    if accept_delegated_cube_if_any(cur_state):
                        return cur_state, [], True
                    cur_state = read_aligned()
                    if not vision_ready():
                        cur_state = _wait_for_vision(
                            robot,
                            read_aligned,
                            cur_state,
                            vision_ready,
                            on_vision_stop,
                            keep_lift=False,
                        )
                        pause_start = monotonic()
                        last_seen_at = pause_start
                        checked_frames = 0
                        deadline = pause_start + SCAN_FRAME_TIMEOUT_SEC
                        continue
                    frame = latest_cube_frame(min_frame_at=last_seen_at)
                    if frame is not None and frame.received_at > last_seen_at:
                        last_seen_at = frame.received_at
                        # 目の前の見切れキューブも含めて確認し、1フレーム抜けで即終了しない
                        cands = detect_cubes_in_frame(
                            cur_state, frame, only_free=True, allow_clipped=True
                        )
                        if cands:
                            return cur_state, cands, False
                        if has_unconfirmed_pawn_visible():
                            continue
                        checked_frames += 1
                        if checked_frames >= SCAN_MIN_FRAMES:
                            break

            if step_idx == SCAN_MAX_STEPS - 1:
                break

            pawns_now = drive_map.pawn_positions()
            cubes_now = current_avoid_cubes()
            if not _turn_clears_obstacles(
                cur_state.position,
                cur_state.heading_deg,
                scan_dir,
                SCAN_STEP_DEG,
                pawns_now,
                cubes_now,
                carrying=False,
                relaxed=True,
            ):
                # 置いたキューブ等が片側にある場合は逆回りで残りを見渡す
                if _turn_clears_obstacles(
                    cur_state.position,
                    cur_state.heading_deg,
                    -scan_dir,
                    SCAN_STEP_DEG,
                    pawns_now,
                    cubes_now,
                    carrying=False,
                    relaxed=True,
                ):
                    scan_dir = -scan_dir
                else:
                    break
            try:
                cur_state = turn_in_place(
                    robot,
                    read_turn,
                    cur_state,
                    scan_dir,
                    SCAN_STEP_DEG,
                    speed=SCAN_TURN_SPEED,
                )
            except _VisionPause as pause:
                cur_state = _wait_for_vision(
                    robot,
                    read_aligned,
                    pause.state,
                    vision_ready,
                    on_vision_stop,
                    keep_lift=False,
                )

        return cur_state, [], False

    def pick_next_patrol_target(cur_pos, pawns, cube_obstacles, goal_pt):
        nonlocal patrol_index
        for _ in range(len(patrol_points)):
            cand = patrol_points[patrol_index % len(patrol_points)]
            patrol_index += 1
            if dist(cur_pos, cand) < 110.0:
                continue
            if any(dist(cand, p) <= PAWN_CLEARANCE_MM + 45.0 for p in pawns):
                continue
            if any(dist(cand, c) <= CUBE_AVOID_CLEARANCE_MM + 50.0 for c in cube_obstacles):
                continue
            if goal_pt is not None and dist(cand, goal_pt) < 110.0:
                continue
            return cand
        return _pick_roam_target(
            table,
            inset,
            cur_pos,
            pawns,
            cube_obstacles,
            pheromone_field,
            visited_roam_cells,
            goal_pt=goal_pt,
        )

    def enter_roam(reason_status=None, *, scan_first=True):
        nonlocal phase, active_pickup, flank_waypoint, carry_detour, roam_target, roam_deadline
        nonlocal path_history, recent_cells, consecutive_escapes, need_scan
        phase = "roam"
        active_pickup = None
        flank_waypoint = None
        carry_detour = None
        roam_target = None
        roam_deadline = 0.0
        need_scan = scan_first
        path_history = [state.position]
        recent_cells.clear()
        consecutive_escapes = 0
        drive_map.unlock_route()
        drive_map.clear_cube_point("Start")
        if reason_status:
            drive_map.set_status(reason_status)

    print("🔍 自律探索を開始します。2個目以降のキューブは避けながら空きCozmoへ即共有します。")

    while True:
        state = _wait_for_vision(
            robot,
            read_aligned,
            state,
            vision_ready,
            on_vision_stop,
            keep_lift=carrying,
        )

        # Hキーによる手動帰還＆角での停止モード
        returning_home = pheromone_field.is_return_home_requested()
        sync_worker_state(state, returning_home_flag=returning_home)

        # 未引受の共有キューブが残っていれば運搬中も含めて一定間隔で空き機体へ再通知する
        if pheromone_field.has_pending_cubes():
            pheromone_field.request_dispatch(force=False)

        if not returning_home:
            if home_parked:
                print("🚀 自律探索を再開します。")
                home_parked = False
                enter_roam("Roaming: searching for cubes...", scan_first=True)
        elif home_parked:
            robot.stop_all_motors()
            if pheromone_field.consume_resume_request():
                home_parked = False
                enter_roam("Roaming: searching for cubes...", scan_first=True)
                print("🚀 自律探索を再開します。")
                continue
            state = read_aligned()
            continue

        # 運搬中にHキーが押された場合は、安全にその場でキューブを下ろしてから帰還する
        if returning_home and carrying:
            print("⚠️ 運搬中に帰還指示を受けたため、キューブを安全に下ろしてから角へ戻ります。")
            state = drop_cube_in_place(
                robot, lambda: read_for_cube(check_pawns=False), drive_map, inset
            )
            carrying = False
            carry_height = None
            carry_detour = None
            flush_vision_after_special_action(restore_pawn_head=True, wait_head=True)
            state = read_aligned()

        # 運搬中は最新フレームの2個目を回避リストへ登録しつつ、空きCozmoへ即共有する
        if carrying and phase == "to_goal":
            carry_extras, clipped_extras = detect_carry_extra_cubes(
                state, latest_cube_frame()
            )
            all_carry_obs = carry_extras + clipped_extras
            if all_carry_obs:
                newly_seen = False
                for extra_pt in all_carry_obs:
                    if register_avoid_cube(extra_pt, ttl=AVOID_CUBE_TTL_SEC):
                        newly_seen = True
                if newly_seen:
                    print(
                        f"🚧 運搬中に別のキューブを検知 "
                        f"(X={all_carry_obs[0][0]:.0f}, Y={all_carry_obs[0][1]:.0f} mm) "
                        "→ 避けながら空きCozmoへ共有します。"
                    )
            if carry_extras:
                confirm_and_share_extra_cubes(carry_extras, dispatch=True)

        pawns = drive_map.pawn_positions()
        ignore_cube_near = (
            active_pickup
            if phase == "to_pickup"
            else (active_goal if phase == "to_goal" else None)
        )
        cube_obstacles = current_avoid_cubes(ignore_near=ignore_cube_near)

        pawn_close_threshold = PAWN_CLEARANCE_MM + 2.0
        cube_close_threshold = CUBE_CLOSE_CLEARANCE_MM + (
            CARRY_CUBE_CLOSE_EXTRA_MM if carrying else 0.0
        )
        close_hit = _nearest_close_obstacle(
            state.position,
            state.heading_deg,
            pawns,
            pawn_close_threshold,
            cube_obstacles,
            cube_close_threshold,
            carrying=carrying,
        )
        if close_hit is not None:
            close_obstacle, is_cube_obs = close_hit
            if consecutive_escapes >= MAX_CONSECUTIVE_ESCAPES:
                if is_cube_obs and not carrying:
                    print("⚠️ キューブ回避で詰まったため一時的に回避記憶をリセットします。")
                    remove_avoid_cube_near(close_obstacle)
                    consecutive_escapes = 0
                    roam_target = None
                    continue
                raise RuntimeError(
                    "障害物から安全距離を確保できなかったため停止しました。"
                )
            consecutive_escapes += 1
            carry_detour = None
            print("⚠️ 障害物（ポーンまたは別キューブ）に接近したため退避して別ルートを探します。")
            state = _escape_from_obstacle(
                robot,
                read_aligned,
                state,
                table,
                inset,
                close_obstacle,
                pawns=pawns,
                carrying=carrying,
            )
            continue

        # --- Hキーによる手動帰還 ---
        if returning_home:
            target = home_pos
            dist_to_target = dist(state.position, target)
            if dist_to_target <= GOAL_RADIUS_MM:
                robot.stop_all_motors()
                state = wait_for_braking(read_aligned)
                drive_map.set_status("Calibrating at corner...")
                calibrate_at_corner(
                    robot,
                    read_for_calibration,
                    adjust_map_transform,
                    drive_map,
                    inset,
                    get_target_pos=lambda: home_pos,
                    pawns=pawns,
                    initial=False,
                )
                flush_vision_after_special_action(restore_pawn_head=True, wait_head=True)
                state = read_aligned()
                deliveries_since_cal = 0
                drive_map.unlock_route()
                drive_map.clear_cube_point("Start")
                drive_map.set_status("Parked at Home (Space to resume)")
                print(
                    "✅ 初期位置へ正確に戻って停止しました"
                    "（Space/Enterで自律探索を再開 / Qで終了）。"
                )
                home_parked = True
                phase = "roam"
                roam_target = None
                flank_waypoint = None
                carry_detour = None
                need_scan = True
                path_history = [state.position]
                recent_cells.clear()
                consecutive_escapes = 0
                continue

            step_limit = min(STEP_DISTANCE_MM, max(18.0, dist_to_target - 10.0))
            step_speed = FORWARD_SPEED_MMPS
            layer_name = "home"
            direct_mode = True

        # --- Phase 0: 自律探索（他機からの回収依頼受付 ＋ スキャン ＋ 巡回） ---
        elif phase == "roam":
            if accept_delegated_cube_if_any(state):
                continue

            cam_on, _ = drive_map.cube_frame()
            goal_pt = get_current_goal()
            if not cam_on:
                drive_map.set_status("Roaming (turn camera ON to find cubes)")
            elif goal_pt is None:
                drive_map.set_status("Roaming (L-Click map to set Goal)")
            else:
                drive_map.set_status("Roaming: searching for Power Cube...")

            # 設置直後の短いクールダウン中は走り出さずに待ってからスキャンへ入る
            if need_scan and cam_on and goal_pt is not None and monotonic() < cube_detect_resume_at:
                state = read_aligned()
                continue

            if not has_unconfirmed_pawn_visible():
                frame_now = latest_cube_frame()
                close_now, _ = cube_box_proximity(frame_now)
                free_now = detect_cubes_in_frame(
                    state, frame_now, only_free=True, allow_clipped=True
                )
                all_now = detect_cubes_in_frame(
                    state, frame_now, only_free=False, allow_clipped=True
                )
                # 拾わないキューブ（設置済み・失敗済み）が近距離に見えたら回避登録を更新する
                for obs_pt in all_now:
                    if (
                        dist(state.position, obs_pt) <= 320.0
                        and all(dist(obs_pt, fp) > 80.0 for fp in free_now)
                    ):
                        register_avoid_cube(obs_pt, ttl=AVOID_CUBE_TTL_SEC)
                cube_obstacles = current_avoid_cubes()

                if free_now or (close_now and monotonic() >= cube_detect_resume_at):
                    stop_wheels()
                    state = wait_for_braking(read_aligned)
                    if confirmation.waiting:
                        continue
                    state, spotted_list, close_ahead, clipped_bottom, all_cands = (
                        confirm_spotted_cube(state)
                    )
                    if confirmation.waiting:
                        continue
                    goal_pt = get_current_goal()

                    if spotted_list and goal_pt is not None:
                        primary = spotted_list[0]
                        extras = spotted_list[1:]
                        remove_avoid_cube_near(primary)
                        active_pickup = primary
                        active_goal = goal_pt
                        flank_waypoint = None
                        need_scan = False
                        drive_map.set_detected_cube(primary)
                        phase = "to_pickup"
                        path_history = [state.position]
                        recent_cells.clear()
                        consecutive_escapes = 0
                        sync_worker_state(state, returning_home_flag=False)
                        drive_map.set_status("Cube spotted! Approaching...")
                        if extras:
                            for extra_pt in extras:
                                register_avoid_cube(extra_pt, ttl=AVOID_CUBE_TTL_SEC)
                            print(
                                f"📦 Power Cube を {len(spotted_list)}個 発見！"
                                f"手前 (X={primary[0]:.0f}, Y={primary[1]:.0f} mm) を自機で回収し、"
                                f"残り {len(extras)}個 は回避登録＆空きCozmoへ共有します。"
                            )
                            pheromone_field.report_extra_cubes(extras, dispatch=True)
                        else:
                            print(
                                f"📦 Power Cube を発見！ (X={primary[0]:.0f}, Y={primary[1]:.0f} mm) "
                                "→ 回収に向かいます。"
                            )
                        continue

                    if close_ahead or clipped_bottom or all_cands:
                        obstacle_pt = (
                            all_cands[0]
                            if all_cands
                            else _ahead(state.position, state.heading_deg, 115.0)
                        )
                        if spotted_list and goal_pt is None:
                            drive_map.set_detected_cube(spotted_list[0])
                            if monotonic() - no_goal_log_at >= 5.0:
                                no_goal_log_at = monotonic()
                                print(
                                    "📦 Power Cube を発見しましたが Goal が未設定です。"
                                    "突撃しないよう避けて探索を続けます（マップ左クリックでGoal指定）。"
                                )
                        register_avoid_cube(obstacle_pt, ttl=AVOID_CUBE_TTL_SEC)
                        roam_target = None
                        if close_ahead or clipped_bottom:
                            state = _escape_from_obstacle(
                                robot,
                                read_aligned,
                                state,
                                table,
                                inset,
                                obstacle_pt,
                                pawns=pawns,
                                carrying=False,
                            )
                        continue

                if need_scan and cam_on and goal_pt is not None and monotonic() >= cube_detect_resume_at:
                    need_scan = False
                    state, scanned_list, got_delegated = scan_around_for_cube(state)
                    if got_delegated:
                        continue
                    if scanned_list:
                        primary = scanned_list[0]
                        extras = scanned_list[1:]
                        remove_avoid_cube_near(primary)
                        active_pickup = primary
                        active_goal = get_current_goal()
                        flank_waypoint = None
                        drive_map.set_detected_cube(primary)
                        phase = "to_pickup"
                        path_history = [state.position]
                        recent_cells.clear()
                        consecutive_escapes = 0
                        sync_worker_state(state, returning_home_flag=False)
                        drive_map.set_status("Cube found by scan! Approaching...")
                        if extras:
                            for extra_pt in extras:
                                register_avoid_cube(extra_pt, ttl=AVOID_CUBE_TTL_SEC)
                            print(
                                f"📦 スキャンで Power Cube を {len(scanned_list)}個 発見！"
                                f"手前を自機で回収し、残り {len(extras)}個 は回避登録＆空きCozmoへ共有します。"
                            )
                            pheromone_field.report_extra_cubes(extras, dispatch=True)
                        else:
                            print(
                                f"📦 スキャンで Power Cube を発見！ "
                                f"(X={primary[0]:.0f}, Y={primary[1]:.0f} mm) → 回収に向かいます。"
                            )
                        continue

            now = monotonic()
            arrived_waypoint = (
                roam_target is not None
                and dist(state.position, roam_target) <= ROAM_ARRIVAL_RADIUS_MM
            )
            if arrived_waypoint:
                roam_target = None
                need_scan = True
                continue

            if roam_target is None or now >= roam_deadline:
                roam_target = pick_next_patrol_target(
                    state.position, pawns, cube_obstacles, goal_pt
                )
                roam_deadline = now + ROAM_WAYPOINT_TIMEOUT_SEC
                recent_cells.clear()

            target = roam_target
            dist_to_target = dist(state.position, target)
            step_limit = min(ROAM_STEP_DISTANCE_MM, max(20.0, dist_to_target - 15.0))
            step_speed = ROAM_SPEED_MMPS
            layer_name = "home"
            direct_mode = True

        # --- Phase 1: 発見したキューブへ接近（途中で見えた2個目も回避登録＆即共有） ---
        elif phase == "to_pickup":
            if pheromone_field.consume_conflict_yield(active_pickup):
                enter_roam("Yielded cube to peer. Searching...", scan_first=True)
                continue

            if has_unconfirmed_pawn_visible():
                stop_wheels()
                state = read_aligned()
                continue

            frame_now = latest_cube_frame()
            close_ahead, clipped_bottom = cube_box_proximity(frame_now)
            live_cands = detect_cubes_in_frame(
                state, frame_now, only_free=True, allow_clipped=True
            )
            if live_cands:
                cur_bearing = degrees(
                    atan2(
                        active_pickup[1] - state.position[1],
                        active_pickup[0] - state.position[0],
                    )
                )
                dist_old = dist(state.position, active_pickup)
                matching = [
                    pt
                    for pt in live_cands
                    if dist(pt, active_pickup) <= PICKUP_TRACK_MATCH_MM
                    or (
                        dist_old > FAR_APPROACH_SWITCH_MM
                        and abs(
                            angle_difference(
                                degrees(
                                    atan2(
                                        pt[1] - state.position[1],
                                        pt[0] - state.position[0],
                                    )
                                ),
                                cur_bearing,
                            )
                        )
                        <= 22.0
                    )
                ]
                if matching:
                    best_cand = min(matching, key=lambda pt: dist(pt, active_pickup))
                    active_pickup = best_cand
                    drive_map.set_detected_cube(best_cand)

                # 自機の目的キューブ以外に別のキューブが映っていれば回避登録＋即共有
                other_cubes = [
                    pt
                    for pt in live_cands
                    if dist(pt, active_pickup) > EXTRA_CUBE_SEP_FROM_TARGET_MM
                ]
                if other_cubes:
                    for extra_pt in other_cubes:
                        register_avoid_cube(extra_pt, ttl=AVOID_CUBE_TTL_SEC)
                    cube_obstacles = current_avoid_cubes(ignore_near=active_pickup)
                    confirm_and_share_extra_cubes(other_cubes, dispatch=True)

            if _pawn_too_close_to_cube(active_pickup, pawns):
                print("⚠️ キューブのすぐ隣にポーンがあるため接触防止のためスキップします。")
                mark_failed_cube(active_pickup)
                enter_roam("Pawn next to cube. Resuming search...", scan_first=False)
                continue

            line_blocked = _line_blocked_by_obstacles(
                state.position, active_pickup, pawns, cube_obstacles, carrying=False
            )
            if line_blocked:
                need_new_flank = (
                    flank_waypoint is None
                    or dist(state.position, flank_waypoint) <= FLANK_ARRIVAL_RADIUS_MM
                    or _line_blocked_by_obstacles(
                        flank_waypoint, active_pickup, pawns, cube_obstacles, carrying=False
                    )
                )
                if need_new_flank:
                    flank_waypoint = _choose_flank_waypoint(
                        table, inset, state.position, active_pickup, pawns, cube_obstacles
                    )
                    if flank_waypoint is None:
                        print("⚠️ 障害物を回り込んでキューブ正面へ入れる位置がないためスキップします。")
                        mark_failed_cube(active_pickup)
                        enter_roam("Obstacle blocks cube approach. Searching...", scan_first=False)
                        continue
                    print(
                        "↪️ 直線上にポーンまたは別キューブがあるため、横へ回り込んでから接近します。"
                    )
                    drive_map.set_status("Flanking obstacle before cube pickup...")

                target = flank_waypoint
                dist_to_target = dist(state.position, target)
                step_limit = min(STEP_DISTANCE_MM, max(18.0, dist_to_target - 10.0))
                step_speed = FORWARD_SPEED_MMPS
                layer_name = "home"
                direct_mode = True
            else:
                flank_waypoint = None
                target = active_pickup
                dist_to_target = dist(state.position, target)
                if close_ahead or clipped_bottom or dist_to_target <= PICKUP_HANDOFF_RADIUS_MM:
                    stop_wheels()
                    state = wait_for_braking(read_aligned)
                    if has_unconfirmed_pawn_visible():
                        continue
                    pawns = drive_map.pawn_positions()
                    cube_obstacles = current_avoid_cubes(ignore_near=active_pickup)
                    if _line_blocked_by_obstacles(
                        state.position, active_pickup, pawns, cube_obstacles, carrying=False
                    ):
                        continue

                    if clipped_bottom:
                        back_clear = table.approaching_edge(
                            state.position, state.heading_deg + 180.0, inset_mm=inset
                        ).travel_mm
                        backoff = min(55.0, max(0.0, back_clear - STOP_MARGIN_MM))
                        if backoff >= 15.0:
                            print("↩️ キューブに近づきすぎたため少し後退して位置を合わせ直します。")
                            state = _back_off_straight(
                                robot, read_aligned, state, backoff
                            )

                    print("📦 キューブ手前に到達しました。マーカーで正面合わせして持ち上げます...")
                    picked_height = None
                    found_cube = None
                    try:
                        state, picked_height, found_cube = acquire_and_pickup_cube(
                            robot,
                            read_for_cube,
                            drive_map,
                            inset,
                            active_pickup,
                            raise_on_not_found=False,
                        )
                    except RuntimeError as exc:
                        msg = str(exc)
                        if any(
                            fatal in msg
                            for fatal in ("段差", "カメラがOFF", "センサーが机の端")
                        ):
                            raise
                        print(f"⚠️ キューブ持ち上げをスキップして探索へ戻ります: {msg}")
                        robot.drive_wheels(0.0, 0.0)
                        robot.set_lift_height(MIN_LIFT_HEIGHT.mm)

                    if found_cube is not None:
                        active_pickup = found_cube

                    goal_pt = get_current_goal()
                    if picked_height is not None and goal_pt is not None:
                        remove_avoid_cube_near(active_pickup)
                        pheromone_field.remove_shared_cube_near(active_pickup)
                        state, carry_height = prepare_carry_posture(
                            state, picked_height
                        )
                        carrying = True
                        active_goal = goal_pt
                        carry_detour = None
                        drive_map.lock_route()
                        # 持ち上げ直後の最新フレームで前方に別キューブがいないか即確認する
                        state, post_pick_frame = wait_fresh_cube_frame(state)
                        carry_ex, clipped_ex = detect_carry_extra_cubes(
                            state, post_pick_frame
                        )
                        for extra_pt in carry_ex + clipped_ex:
                            register_avoid_cube(extra_pt, ttl=AVOID_CUBE_TTL_SEC)
                        if carry_ex:
                            confirm_and_share_extra_cubes(carry_ex, dispatch=True)

                        phase = "to_goal"
                        path_history = [state.position]
                        recent_cells.clear()
                        consecutive_escapes = 0
                        drive_map.set_status("Carrying cube to Goal via pheromone")
                        print(
                            "🚚 キューブ保持成功！リフト最上部＋下向き視点で"
                            "ポーンと別キューブを避けながら Goal へ運搬します。"
                        )
                    else:
                        if picked_height is not None:
                            state = drop_cube_in_place(
                                robot,
                                lambda: read_for_cube(check_pawns=False),
                                drive_map,
                                inset,
                            )
                        carrying = False
                        carry_height = None
                        carry_detour = None
                        back_clear = table.approaching_edge(
                            state.position, state.heading_deg + 180.0, inset_mm=inset
                        ).travel_mm
                        extra_back = min(45.0, max(0.0, back_clear - STOP_MARGIN_MM))
                        if extra_back >= 15.0:
                            state = _back_off_straight(
                                robot,
                                lambda: read_for_cube(check_pawns=False),
                                state,
                                extra_back,
                            )
                        mark_failed_cube(active_pickup)
                        flush_vision_after_special_action(
                            restore_pawn_head=True, wait_head=True
                        )
                        state = read_aligned()
                        print("🔍 持ち上げできなかったため、別のキューブを探しに行きます。")
                        enter_roam("Pickup skipped. Resuming search...", scan_first=True)
                    continue

                if dist_to_target > FAR_APPROACH_SWITCH_MM:
                    step_limit = min(
                        FAR_APPROACH_STEP_MM,
                        max(20.0, dist_to_target - PICKUP_HANDOFF_RADIUS_MM),
                    )
                    step_speed = FAR_APPROACH_SPEED_MMPS
                else:
                    step_limit = min(
                        PICKUP_APPROACH_STEP_MM,
                        max(15.0, dist_to_target - PICKUP_HANDOFF_RADIUS_MM + 20.0),
                    )
                    step_speed = PICKUP_APPROACH_SPEED_MMPS
                layer_name = "home"
                direct_mode = True

        # --- Phase 2: Goal へフェロモン運搬 → 精密設置（別キューブは迂回経由点で大回り回避） ---
        elif phase == "to_goal":
            dist_to_goal = dist(state.position, active_goal)
            goal_line_blocked = (
                dist_to_goal > 45.0
                and _line_blocked_by_obstacles(
                    state.position, active_goal, pawns, cube_obstacles, carrying=True
                )
            )
            if dist_to_goal <= DELIVERY_HANDOFF_RADIUS_MM and not goal_line_blocked:
                stop_wheels()
                state = wait_for_braking(read_aligned)
                print("🎯 Goal 付近に到達しました。キューブを精密設置します...")
                delivery_height = min(carry_height, robot.lift_position.height.mm)
                state = deliver_cube_at_goal(
                    robot,
                    lambda: read_for_cube(check_pawns=False),
                    drive_map,
                    inset,
                    active_goal,
                    delivery_height,
                )
                carrying = False
                carry_height = None
                carry_detour = None

                # 設置後にその場で360°スキャンできるよう、置いたキューブから145mm以上離れる
                if dist(state.position, active_goal) < 145.0:
                    back_clear = table.approaching_edge(
                        state.position, state.heading_deg + 180.0, inset_mm=inset
                    ).travel_mm
                    extra_back = min(
                        max(0.0, 150.0 - dist(state.position, active_goal)),
                        max(0.0, back_clear - STOP_MARGIN_MM),
                    )
                    if extra_back >= 12.0:
                        state = _back_off_straight(
                            robot,
                            lambda: read_for_cube(check_pawns=False),
                            state,
                            extra_back,
                        )

                flush_vision_after_special_action(
                    restore_pawn_head=True, wait_head=True
                )
                state = read_aligned()

                path_history.append(active_goal)
                pheromone_field.reinforce_path(path_history, layer_name="goal")
                register_avoid_cube(active_goal, ttl=DELIVERED_CUBE_AVOID_TTL_SEC)
                deliveries_since_cal += 1
                cube_detect_resume_at = monotonic() + POST_DELIVERY_COOLDOWN_SEC
                drive_map.unlock_route()
                drive_map.clear_cube_point("Start")

                if (
                    CALIBRATE_EVERY_N_DELIVERIES > 0
                    and deliveries_since_cal >= CALIBRATE_EVERY_N_DELIVERIES
                ):
                    print("🏁 運搬完了！角で位置・角度を補正してから自動で探索を再開します。")
                    drive_map.set_status("Delivered! Auto-calibrating at corner...")
                    phase = "to_home"
                    path_history = [state.position]
                    recent_cells.clear()
                    consecutive_escapes = 0
                else:
                    print("🏁 運搬完了！角へ戻らずそのまま次のキューブを探しに行きます。")
                    enter_roam("Delivered! Searching for next cube...", scan_first=True)
                continue

            # Goal までの直線上に別キューブやポーンがあれば横へ大回りする経由点を設定する
            if goal_line_blocked:
                need_new_detour = (
                    carry_detour is None
                    or dist(state.position, carry_detour) <= CARRY_DETOUR_ARRIVAL_MM
                    or _line_blocked_by_obstacles(
                        state.position, carry_detour, pawns, cube_obstacles, carrying=True
                    )
                )
                if need_new_detour:
                    new_detour = _choose_carry_detour_waypoint(
                        table, inset, state.position, active_goal, pawns, cube_obstacles
                    )
                    if new_detour is not None:
                        carry_detour = new_detour
                        print(
                            f"↪️ 運搬経路上に障害物があるため大回り迂回します "
                            f"(経由: X={carry_detour[0]:.0f}, Y={carry_detour[1]:.0f} mm)"
                        )
                        drive_map.set_status("Detouring around cube while carrying...")
                    else:
                        carry_detour = None
            else:
                carry_detour = None

            if carry_detour is not None:
                target = carry_detour
                dist_to_target = dist(state.position, target)
                step_limit = min(STEP_DISTANCE_MM, max(18.0, dist_to_target - 10.0))
                step_speed = CARRY_FORWARD_SPEED_MMPS
                layer_name = "goal"
                direct_mode = True
            else:
                target = active_goal
                dist_to_target = dist_to_goal
                step_limit = min(STEP_DISTANCE_MM, max(18.0, dist_to_target - 15.0))
                step_speed = CARRY_FORWARD_SPEED_MMPS
                layer_name = "goal"
                direct_mode = False

        # --- Phase 3: 定期の角3点タッチ自己位置補正（CALIBRATE_EVERY_N_DELIVERIES > 0 時） ---
        else:
            target = home_pos
            dist_to_target = dist(state.position, target)
            if dist_to_target <= GOAL_RADIUS_MM:
                robot.stop_all_motors()
                state = wait_for_braking(read_aligned)
                print("🧭 定期の角3点タッチで自己位置・角度を補正します...")
                drive_map.set_status("Auto-calibrating at corner...")
                calibrate_at_corner(
                    robot,
                    read_for_calibration,
                    adjust_map_transform,
                    drive_map,
                    inset,
                    get_target_pos=lambda: home_pos,
                    pawns=pawns,
                    initial=False,
                )
                flush_vision_after_special_action(
                    restore_pawn_head=True, wait_head=True
                )
                state = read_aligned()
                deliveries_since_cal = 0
                print("🔍 補正完了！そのまま自律探索を再開します。")
                enter_roam("Calibrated! Searching for next cube...", scan_first=True)
                continue

            step_limit = min(STEP_DISTANCE_MM, max(18.0, dist_to_target - 15.0))
            step_speed = FORWARD_SPEED_MMPS
            layer_name = "home"
            direct_mode = True

        # --- 進行方向選択・旋回・1ステップ前進 ---
        choice = _choose_next_heading(
            table=table,
            inset=inset,
            field=pheromone_field,
            pos=state.position,
            current_heading_deg=state.heading_deg,
            target=target,
            layer_name=layer_name,
            pawns=pawns,
            cube_obstacles=cube_obstacles,
            recent_cells=recent_cells,
            step_limit_mm=step_limit,
            relaxed=False,
            direct_mode=direct_mode,
            carrying=carrying,
        )
        if choice is None:
            step_limit = min(step_limit, 24.0)
            choice = _choose_next_heading(
                table=table,
                inset=inset,
                field=pheromone_field,
                pos=state.position,
                current_heading_deg=state.heading_deg,
                target=target,
                layer_name=layer_name,
                pawns=pawns,
                cube_obstacles=cube_obstacles,
                recent_cells=recent_cells,
                step_limit_mm=step_limit,
                relaxed=True,
                direct_mode=direct_mode,
                carrying=carrying,
            )

        if choice is None:
            if phase == "roam":
                roam_target = None
            elif phase == "to_goal":
                carry_detour = None
            elif phase == "to_pickup":
                print("⚠️ キューブへの接近経路が塞がれているためスキップして探索へ戻ります。")
                mark_failed_cube(active_pickup)
                enter_roam("Route blocked. Resuming search...", scan_first=False)
                continue

            if consecutive_escapes < MAX_CONSECUTIVE_ESCAPES:
                consecutive_escapes += 1
                all_obs = pawns + cube_obstacles
                nearest = min(
                    all_obs, key=lambda p: dist(state.position, p), default=None
                )
                print("⚠️ 旋回スペース確保のため少し退避します。")
                if nearest is not None:
                    state = _escape_from_obstacle(
                        robot,
                        read_aligned,
                        state,
                        table,
                        inset,
                        nearest,
                        pawns=pawns,
                        carrying=carrying,
                    )
                else:
                    state = _escape_toward_center(
                        robot,
                        read_aligned,
                        state,
                        table,
                        inset,
                        carrying=carrying,
                    )
                continue

            min_clear = min(table.clearances(state.position))
            raise RuntimeError(
                "机の端や障害物を避けて進める安全な方向が見つかりませんでした。"
                f" (端までの余裕={min_clear:.0f}mm / 安全基準={inset:.0f}mm / ポーン={len(pawns)}個)"
            )

        consecutive_escapes = 0
        _, turn_plan = choice

        if turn_plan is not None:
            direction, turn_angle = turn_plan
            try:
                state = turn_in_place(
                    robot, read_turn, state, direction, turn_angle
                )
            except _VisionPause as pause:
                state = _wait_for_vision(
                    robot,
                    read_aligned,
                    pause.state,
                    vision_ready,
                    on_vision_stop,
                    keep_lift=carrying,
                )
                continue

            # 運搬中の旋回直後は、新しい向きの最新フレームを待ってから前進可否を判定する
            if carrying and phase == "to_goal":
                state, fresh_frame = wait_fresh_cube_frame(state)
                extras_after_turn, clipped_after_turn = detect_carry_extra_cubes(
                    state, fresh_frame
                )
                all_after_turn = extras_after_turn + clipped_after_turn
                if all_after_turn:
                    for extra_pt in all_after_turn:
                        register_avoid_cube(extra_pt, ttl=AVOID_CUBE_TTL_SEC)
                    if extras_after_turn:
                        confirm_and_share_extra_cubes(extras_after_turn, dispatch=True)
                    if (
                        _blocking_cube(
                            state.position,
                            state.heading_deg,
                            all_after_turn,
                            step_limit + CARRY_FRONT_MM + CUBE_AVOID_CLEARANCE_MM,
                            carrying=True,
                        )
                        is not None
                        or any(
                            _obstacle_clearance(
                                state.position, state.heading_deg, pt, carrying=True
                            )
                            <= CUBE_AVOID_CLEARANCE_MM
                            for pt in all_after_turn
                        )
                    ):
                        carry_detour = None
                        continue

            if not returning_home and not carrying and not has_unconfirmed_pawn_visible():
                f_after_turn = latest_cube_frame()
                close_t, _ = cube_box_proximity(f_after_turn)
                if phase == "roam" and (
                    close_t
                    or detect_cubes_in_frame(
                        state, f_after_turn, only_free=True, allow_clipped=True
                    )
                ):
                    continue
                if phase == "to_pickup" and flank_waypoint is None and close_t:
                    continue

        def should_stop_for_cube(cur_st):
            if carrying:
                frame_live = latest_cube_frame()
                if frame_live is None:
                    return False
                carry_extras, clipped_extras = detect_carry_extra_cubes(
                    cur_st, frame_live
                )
                all_live_obs = carry_extras + clipped_extras
                if not all_live_obs:
                    return False
                should_break = False
                for extra_pt in all_live_obs:
                    register_avoid_cube(extra_pt, ttl=AVOID_CUBE_TTL_SEC)
                    if (
                        _blocking_cube(
                            cur_st.position,
                            cur_st.heading_deg,
                            (extra_pt,),
                            step_limit + CARRY_FRONT_MM + CUBE_AVOID_CLEARANCE_MM,
                            carrying=True,
                        )
                        is not None
                        or _obstacle_clearance(
                            cur_st.position,
                            cur_st.heading_deg,
                            extra_pt,
                            carrying=True,
                        )
                        <= CUBE_AVOID_CLEARANCE_MM
                    ):
                        should_break = True
                if carry_extras:
                    confirm_and_share_extra_cubes(carry_extras, dispatch=True)
                return should_break

            if has_unconfirmed_pawn_visible():
                return False
            frame_live = latest_cube_frame()
            if frame_live is None:
                return False
            close_live, _ = cube_box_proximity(frame_live)
            if close_live and not (phase == "to_pickup" and flank_waypoint is not None):
                return True
            if phase == "roam" and not returning_home:
                return bool(
                    detect_cubes_in_frame(
                        cur_st, frame_live, only_free=True, allow_clipped=True
                    )
                )
            return False

        state, stepped = _advance_step(
            robot,
            read_aligned,
            state,
            table,
            inset,
            step_limit,
            speed=step_speed,
            get_pawns=drive_map.pawn_positions,
            get_cubes=lambda: current_avoid_cubes(ignore_near=ignore_cube_near),
            vision_ready=vision_ready,
            on_vision_stop=on_vision_stop,
            carrying=carrying,
            stop_on_cube=should_stop_for_cube,
        )

        if not returning_home and phase == "to_home" and not carrying:
            f_live = latest_cube_frame()
            close_live, _ = cube_box_proximity(f_live)
            if close_live:
                cands = detect_cubes_in_frame(
                    state, f_live, only_free=False, allow_clipped=True
                )
                obs_pt = (
                    cands[0]
                    if cands
                    else _ahead(state.position, state.heading_deg, 115.0)
                )
                register_avoid_cube(obs_pt, ttl=AVOID_CUBE_TTL_SEC)

        if stepped and not returning_home:
            cell = pheromone_field.world_to_cell(*state.position)
            if phase == "to_goal":
                path_history.append(state.position)
                pheromone_field.deposit_breadcrumb(
                    "goal", state.position[0], state.position[1], amount=0.20
                )
            elif phase == "roam":
                if not visited_roam_cells or visited_roam_cells[-1] != cell:
                    visited_roam_cells.append(cell)
                    visited_roam_cells = visited_roam_cells[-35:]

            if not recent_cells or recent_cells[-1] != cell:
                recent_cells.append(cell)
                recent_cells = recent_cells[-10:]


def _estimate_clipped_cube_point(state, width, height, box, pitch_rad):
    """画面端に見切れた・至近距離のキューブ枠から概算の世界座標 (x, y) を求める。"""
    x1, y1, x2, y2 = box
    box_w = x2 - x1
    box_h = y2 - y1
    if box_w < 4.0 or box_h < height / 50.0:
        return None

    focal_x = FOCAL_LENGTH_PX * width / 320.0
    focal_y = FOCAL_LENGTH_PX * height / 240.0
    cos_pitch = cos(pitch_rad)
    sin_pitch = sin(pitch_rad)

    full_w = x1 > 2.0 and x2 < width - 2.0
    full_h = y1 > 2.0 and y2 < height - 2.0
    depths = []
    if full_h:
        top_forward = cos_pitch - sin_pitch * (height / 2.0 - y1) / focal_y
        bottom_forward = cos_pitch - sin_pitch * (height / 2.0 - y2) / focal_y
        if top_forward > 0.1 and bottom_forward > 0.1:
            depths.append(
                POWER_CUBE_SIDE_MM * focal_y * top_forward * bottom_forward / box_h
            )
    if full_w:
        # 正面44mm〜斜め62mmの中間幅50mmで距離を見積もる
        depths.append(50.0 * focal_x / box_w)

    depth = sum(depths) / len(depths) if depths else 75.0
    depth = max(55.0, min(depth, 500.0))

    half_px = (50.0 * focal_x / depth) / 2.0
    if x1 <= 2.0 and x2 < width - 2.0:
        cx = x2 - half_px
    elif x2 >= width - 2.0 and x1 > 2.0:
        cx = x1 + half_px
    else:
        cx = (x1 + x2) / 2.0

    lateral = (width / 2.0 - cx) * depth / focal_x
    dx, dy = rotate_point(
        (CAMERA_FORWARD_MM + depth + POWER_CUBE_SIDE_MM / 2.0, lateral),
        state.heading_deg,
    )
    return state.position[0] + dx, state.position[1] + dy


def _obstacle_clearance(pos, heading_deg, obstacle, *, carrying=False):
    """機体（運搬中は保持キューブ前端まで含む外形）から障害物中心までの距離を返す。"""
    rx, ry = rotate_point(
        (obstacle[0] - pos[0], obstacle[1] - pos[1]), -heading_deg
    )
    front = CARRY_FRONT_MM if carrying else FRONT_MM
    half_w = CARRY_HALF_WIDTH_MM if carrying else HALF_WIDTH_MM
    return hypot(
        max(rx - front, -REAR_MM - rx, 0.0),
        max(abs(ry) - half_w, 0.0),
    )


def _turn_clears_obstacles(
    pos,
    heading,
    direction,
    angle,
    pawns,
    cube_obstacles,
    *,
    carrying=False,
    relaxed=False,
):
    """旋回中に機体および運搬中キューブがポーン・別キューブに接触しないか確認する。"""
    if not pawns and not cube_obstacles:
        return True
    center = _ahead(pos, heading, -TURN_CENTER_BACK_MM)
    steps = max(1, ceil(angle / 5.0))
    pawn_min = PAWN_CLEARANCE_MM + (1.0 if relaxed else 4.0)
    cube_base = CUBE_CLOSE_CLEARANCE_MM + (
        CARRY_CUBE_CLOSE_EXTRA_MM if carrying else 0.0
    )
    cube_min = cube_base + (2.0 if relaxed else 8.0)
    for step in range(steps + 1):
        yaw = heading + direction * angle * step / steps
        pose = _ahead(center, yaw, TURN_CENTER_BACK_MM)
        if any(
            _obstacle_clearance(pose, yaw, pawn, carrying=carrying) <= pawn_min
            for pawn in pawns
        ):
            return False
        if any(
            _obstacle_clearance(pose, yaw, cube, carrying=carrying) <= cube_min
            for cube in cube_obstacles
        ):
            return False
    return True


def _cluster_cube_points(points, merge_distance_mm):
    """近接した重複検知枠を1個のキューブ中心へまとめる。"""
    clusters = []
    for pt in points:
        matched = None
        for cluster in clusters:
            cx = sum(p[0] for p in cluster) / len(cluster)
            cy = sum(p[1] for p in cluster) / len(cluster)
            if dist(pt, (cx, cy)) <= merge_distance_mm:
                matched = cluster
                break
        if matched is not None:
            matched.append(pt)
        else:
            clusters.append([pt])
    return [
        (sum(p[0] for p in c) / len(c), sum(p[1] for p in c) / len(c))
        for c in clusters
    ]


def _clamp_inside_table(point, table, *, margin=25.0):
    u, v = rotate_point(point, -table.angle_deg)
    u = min(table.u_max - margin, max(table.u_min + margin, u))
    v = min(table.v_max - margin, max(table.v_min + margin, v))
    return rotate_point((u, v), table.angle_deg)


def _build_patrol_points(table, inset):
    """机の中央→4象限の順に見通しの良い巡回ポイントを作る。"""
    margin = inset + ROAM_EDGE_EXTRA_MM + 10.0
    u_mid = (table.u_min + table.u_max) / 2.0
    v_mid = (table.v_min + table.v_max) / 2.0
    u_lo = min(u_mid, max(table.u_min + margin, table.u_min + table.width * 0.28))
    u_hi = max(u_mid, min(table.u_max - margin, table.u_max - table.width * 0.28))
    v_lo = min(v_mid, max(table.v_min + margin, table.v_min + table.depth * 0.28))
    v_hi = max(v_mid, min(table.v_max - margin, table.v_max - table.depth * 0.28))
    uvs = [
        (u_mid, v_mid),
        (u_lo, v_lo),
        (u_hi, v_lo),
        (u_lo, v_hi),
        (u_hi, v_hi),
    ]
    return [rotate_point(uv, table.angle_deg) for uv in uvs]


def _pawn_too_close_to_cube(cube, pawns):
    return any(dist(cube, p) < PAWN_CUBE_MIN_SEP_MM for p in pawns)


def _line_blocked_by_obstacles(start, end, pawns, cube_obstacles, *, carrying=False):
    """start→end の直線（接近コリドー）上にポーンまたは別キューブが入っているか判定する。"""
    if not pawns and not cube_obstacles:
        return False
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length2 = dx * dx + dy * dy
    if length2 < 1e-6:
        return False
    half_w = CARRY_HALF_WIDTH_MM if carrying else HALF_WIDTH_MM
    pawn_corridor = half_w + PAWN_CLEARANCE_MM + 8.0
    cube_corridor = half_w + CUBE_AVOID_CLEARANCE_MM + (8.0 if carrying else 4.0)

    for pawn in pawns:
        t = ((pawn[0] - start[0]) * dx + (pawn[1] - start[1]) * dy) / length2
        if -0.05 <= t <= 1.0:
            proj = (start[0] + dx * t, start[1] + dy * t)
            if dist(pawn, proj) <= pawn_corridor:
                return True

    for cube in cube_obstacles:
        t = ((cube[0] - start[0]) * dx + (cube[1] - start[1]) * dy) / length2
        if -0.05 <= t <= 0.95:
            proj = (start[0] + dx * t, start[1] + dy * t)
            if dist(cube, proj) <= cube_corridor:
                return True
    return False


def _choose_carry_detour_waypoint(table, inset, pos, goal, pawns, cube_obstacles):
    """運搬中に進路を塞ぐ別キューブ・ポーンの横へ大きく回り込む経由点を選ぶ。"""
    dx = goal[0] - pos[0]
    dy = goal[1] - pos[1]
    length2 = dx * dx + dy * dy
    if length2 < 1e-6:
        return None
    goal_heading = degrees(atan2(dy, dx))
    pawn_corridor = CARRY_HALF_WIDTH_MM + PAWN_CLEARANCE_MM + 8.0
    cube_corridor = CARRY_HALF_WIDTH_MM + CUBE_AVOID_CLEARANCE_MM + 8.0

    blockers = []
    for pawn in pawns:
        t = ((pawn[0] - pos[0]) * dx + (pawn[1] - pos[1]) * dy) / length2
        if -0.05 <= t <= 1.0:
            proj = (pos[0] + dx * t, pos[1] + dy * t)
            if dist(pawn, proj) <= pawn_corridor:
                blockers.append((dist(pos, pawn), pawn))
    for cube in cube_obstacles:
        t = ((cube[0] - pos[0]) * dx + (cube[1] - pos[1]) * dy) / length2
        if -0.05 <= t <= 0.95:
            proj = (pos[0] + dx * t, pos[1] + dy * t)
            if dist(cube, proj) <= cube_corridor:
                blockers.append((dist(pos, cube), cube))
    if not blockers:
        return None

    _, blocker = min(blockers, key=lambda item: item[0])
    pawn_margin = CARRY_HALF_WIDTH_MM + PAWN_CLEARANCE_MM + 16.0
    cube_margin = CARRY_HALF_WIDTH_MM + CUBE_AVOID_CLEARANCE_MM + 16.0
    edge_min = max(inset, CARRY_EDGE_MARGIN_MM) + 12.0

    best = None
    best_cost = float("inf")
    for side in (1.0, -1.0):
        for lat in (150.0, 185.0, 220.0):
            for along in (0.0, 45.0, -35.0):
                ox, oy = rotate_point((along, side * lat), goal_heading)
                cand = (blocker[0] + ox, blocker[1] + oy)
                if dist(pos, cand) < 50.0:
                    continue
                if min(table.clearances(cand)) <= edge_min:
                    continue
                if any(dist(cand, p) <= pawn_margin for p in pawns):
                    continue
                if any(dist(cand, c) <= cube_margin for c in cube_obstacles):
                    continue
                if _line_blocked_by_obstacles(
                    pos, cand, pawns, cube_obstacles, carrying=True
                ):
                    continue
                second_blocked = _line_blocked_by_obstacles(
                    cand, goal, pawns, cube_obstacles, carrying=True
                )
                cost = (
                    dist(pos, cand)
                    + dist(cand, goal)
                    + (180.0 if second_blocked else 0.0)
                )
                if cost < best_cost:
                    best_cost = cost
                    best = cand
    return best


def _choose_flank_waypoint(table, inset, pos, cube, pawns, cube_obstacles):
    """ポーンや別キューブを挟まずにキューブへ直線接近できる側面の立ち位置を選ぶ。"""
    best = None
    best_cost = float("inf")
    pawn_margin = HALF_WIDTH_MM + PAWN_CLEARANCE_MM + 16.0
    cube_margin = HALF_WIDTH_MM + CUBE_AVOID_CLEARANCE_MM + 12.0

    for radius in (165.0, 200.0):
        for deg in range(0, 360, 22):
            rad = radians(deg)
            cand = (cube[0] + radius * cos(rad), cube[1] + radius * sin(rad))
            if min(table.clearances(cand)) <= inset + 12.0:
                continue
            if any(dist(cand, p) <= pawn_margin for p in pawns):
                continue
            if any(dist(cand, c) <= cube_margin for c in cube_obstacles):
                continue
            if _line_blocked_by_obstacles(
                cand, cube, pawns, cube_obstacles, carrying=False
            ):
                continue
            cost = dist(pos, cand) + (
                120.0
                if _line_blocked_by_obstacles(
                    pos, cand, pawns, cube_obstacles, carrying=False
                )
                else 0.0
            )
            if cost < best_cost:
                best_cost = cost
                best = cand
    return best


def _back_off_straight(robot, read, state, distance_mm):
    start_pos = state.position
    deadline = monotonic() + max(2.0, distance_mm / ESCAPE_SPEED_MMPS + 1.0)
    robot.drive_wheels(-ESCAPE_SPEED_MMPS, -ESCAPE_SPEED_MMPS)
    try:
        while dist(state.position, start_pos) < distance_mm:
            state = read()
            if monotonic() >= deadline:
                break
    finally:
        robot.stop_all_motors()
    return wait_for_braking(read)


def _pick_roam_target(
    table, inset, current_pos, pawns, cube_obstacles, field, visited_cells, *, goal_pt=None
):
    """机の安全エリア内で、未訪問かつ現在地から離れた次の巡回地点を選ぶ。"""
    margin = inset + ROAM_EDGE_EXTRA_MM
    u_lo = min(table.u_min + margin, (table.u_min + table.u_max) / 2.0)
    u_hi = max(table.u_max - margin, (table.u_min + table.u_max) / 2.0)
    v_lo = min(table.v_min + margin, (table.v_min + table.v_max) / 2.0)
    v_hi = max(table.v_max - margin, (table.v_min + table.v_max) / 2.0)

    best_point = _table_center(table)
    best_score = -1e9
    recent_set = set(visited_cells[-18:])
    min_dist_pref = min(180.0, max(90.0, min(table.width, table.depth) * 0.35))

    for _ in range(18):
        u = random.uniform(u_lo, u_hi)
        v = random.uniform(v_lo, v_hi)
        pt = rotate_point((u, v), table.angle_deg)
        if any(dist(pt, p) <= PAWN_CLEARANCE_MM + 45.0 for p in pawns):
            continue
        if any(dist(pt, c) <= CUBE_AVOID_CLEARANCE_MM + 55.0 for c in cube_obstacles):
            continue
        cell = field.world_to_cell(*pt)
        if field.is_blocked_cell(cell):
            continue

        d_cur = dist(current_pos, pt)
        score = min(d_cur, 320.0)
        if d_cur < min_dist_pref:
            score -= 180.0
        if cell in recent_set:
            score -= 160.0
        if goal_pt is not None and dist(pt, goal_pt) < 120.0:
            score -= 100.0
        if score > best_score:
            best_score = score
            best_point = pt

    return best_point


def _table_center(table):
    u_mid = (table.u_min + table.u_max) / 2.0
    v_mid = (table.v_min + table.v_max) / 2.0
    return rotate_point((u_mid, v_mid), table.angle_deg)


def _blocking_cube(pos, heading_deg, cubes, lookahead_mm, *, carrying=False):
    half_w = CARRY_HALF_WIDTH_MM if carrying else HALF_WIDTH_MM
    lat_limit = half_w + CUBE_AVOID_CLEARANCE_MM
    for cube in cubes:
        rx, ry = rotate_point(
            (cube[0] - pos[0], cube[1] - pos[1]), -heading_deg
        )
        if 0 < rx <= lookahead_mm and abs(ry) <= lat_limit:
            return cube
    return None


def _nearest_close_obstacle(
    pos, heading_deg, pawns, pawn_thresh, cubes, cube_thresh, *, carrying=False
):
    close = [
        (_obstacle_clearance(pos, heading_deg, pawn, carrying=carrying), pawn, False)
        for pawn in pawns
        if _obstacle_clearance(pos, heading_deg, pawn, carrying=carrying) <= pawn_thresh
    ]
    close.extend(
        (_obstacle_clearance(pos, heading_deg, cube, carrying=carrying) - 10.0, cube, True)
        for cube in cubes
        if _obstacle_clearance(pos, heading_deg, cube, carrying=carrying) <= cube_thresh
    )
    if not close:
        return None
    _, point, is_cube = min(close, key=lambda item: item[0])
    return point, is_cube


def _escape_from_obstacle(
    robot, read, state, table, inset, obstacle, *, pawns=(), carrying=False
):
    rel_x, rel_y = rotate_point(
        (obstacle[0] - state.position[0], obstacle[1] - state.position[1]),
        -state.heading_deg,
    )
    if abs(rel_x) < 18.0 and abs(rel_y) > 10.0:
        away_heading = degrees(
            atan2(state.position[1] - obstacle[1], state.position[0] - obstacle[0])
        )
        turn_diff = angle_difference(away_heading, state.heading_deg)
        can_turn = (
            min(table.clearances(state.position)) > inset
            and (
                not carrying
                or _carry_turn_is_clear(
                    table, inset, state.position, state.heading_deg, away_heading
                )
            )
        )
        if can_turn and abs(turn_diff) > 15.0:
            state = turn_in_place(
                robot, read, state, 1 if turn_diff > 0 else -1, abs(turn_diff)
            )
            return _move_escape(
                robot, read, state, table, inset, 1.0, obstacle=obstacle, carrying=carrying
            )

    preferred_sign = -1.0 if rel_x >= 0.0 else 1.0
    before = state.position
    state = _move_escape(
        robot, read, state, table, inset, preferred_sign, obstacle=obstacle, carrying=carrying
    )

    if dist(state.position, before) < 8.0 and min(table.clearances(state.position)) > inset:
        center = _table_center(table)
        away_heading = degrees(
            atan2(center[1] - state.position[1], center[0] - state.position[0])
        )
        turn_diff = angle_difference(away_heading, state.heading_deg)
        if (
            abs(turn_diff) > 15.0
            and (
                not carrying
                or _carry_turn_is_clear(
                    table, inset, state.position, state.heading_deg, away_heading
                )
            )
        ):
            state = turn_in_place(
                robot, read, state, 1 if turn_diff > 0 else -1, abs(turn_diff)
            )
            state = _move_escape(
                robot, read, state, table, inset, 1.0, obstacle=obstacle, carrying=carrying
            )
    return state


def _escape_toward_center(robot, read, state, table, inset, *, carrying=False):
    center = _table_center(table)
    rel_x, _ = rotate_point(
        (center[0] - state.position[0], center[1] - state.position[1]),
        -state.heading_deg,
    )
    preferred_sign = -1.0 if carrying else (1.0 if rel_x >= 0.0 else -1.0)
    return _move_escape(
        robot, read, state, table, inset, preferred_sign, obstacle=None, carrying=carrying
    )


def _move_escape(
    robot, read, state, table, inset, preferred_sign, *, obstacle=None, carrying=False
):
    chosen_sign = None
    escape_dist = 0.0
    for move_sign in (preferred_sign, -preferred_sign):
        move_heading = (
            state.heading_deg
            if move_sign > 0
            else _wrap_deg(state.heading_deg + 180.0)
        )
        avail = table.approaching_edge(
            state.position, move_heading, inset_mm=max(0.0, inset - 15.0)
        ).travel_mm
        if carrying and move_sign > 0:
            cube = _ahead(state.position, state.heading_deg, CARRY_OFFSET_MM)
            cube_avail = table.approaching_edge(
                cube, state.heading_deg, inset_mm=CARRY_EDGE_MARGIN_MM
            ).travel_mm
            avail = min(avail, cube_avail)
        dist_cand = min(ESCAPE_DISTANCE_MM, max(0.0, avail - 8.0))
        if dist_cand >= 10.0:
            chosen_sign = move_sign
            escape_dist = dist_cand
            break

    if chosen_sign is None:
        if carrying:
            robot.drive_wheels(0.0, 0.0)
        else:
            robot.stop_all_motors()
        return wait_for_braking(read)

    start_pos = state.position
    deadline = monotonic() + ESCAPE_TIMEOUT_SECONDS
    speed = ESCAPE_SPEED_MMPS * chosen_sign
    clear_target = CUBE_AVOID_CLEARANCE_MM + 10.0
    robot.drive_wheels(speed, speed)
    try:
        while True:
            state = read()
            if dist(state.position, start_pos) >= escape_dist:
                break
            if (
                obstacle is not None
                and _obstacle_clearance(
                    state.position, state.heading_deg, obstacle, carrying=carrying
                )
                >= clear_target
            ):
                break
            if monotonic() >= deadline:
                break
    finally:
        if carrying:
            robot.drive_wheels(0.0, 0.0)
        else:
            robot.stop_all_motors()
    return wait_for_braking(read)


def _plan_safe_turn(
    pos,
    current_heading_deg,
    desired_heading,
    pawns,
    cube_obstacles,
    *,
    carrying=False,
    relaxed=False,
    table=None,
    inset=0.0,
):
    angle_diff = angle_difference(desired_heading, current_heading_deg)
    if abs(angle_diff) <= 12.0:
        return None

    direction = 1 if angle_diff >= 0 else -1
    angle = abs(angle_diff)

    def edge_clear(turn_dir, turn_deg):
        if not carrying or table is None:
            return True
        samples = max(1, ceil(turn_deg / 10.0))
        return all(
            _carry_pose_is_clear(
                table, inset, pos, current_heading_deg + turn_dir * turn_deg * i / samples
            )
            for i in range(samples + 1)
        )

    if edge_clear(direction, angle) and _turn_clears_obstacles(
        pos,
        current_heading_deg,
        direction,
        angle,
        pawns,
        cube_obstacles,
        carrying=carrying,
        relaxed=relaxed,
    ):
        return (direction, angle)

    alt_angle = 360.0 - angle
    if (
        alt_angle <= MAX_ALT_TURN_DEG
        and edge_clear(-direction, alt_angle)
        and _turn_clears_obstacles(
            pos,
            current_heading_deg,
            -direction,
            alt_angle,
            pawns,
            cube_obstacles,
            carrying=carrying,
            relaxed=relaxed,
        )
    ):
        return (-direction, alt_angle)

    return False


def _choose_next_heading(
    *,
    table,
    inset,
    field,
    pos,
    current_heading_deg,
    target,
    layer_name,
    pawns,
    cube_obstacles,
    recent_cells,
    step_limit_mm,
    relaxed=False,
    direct_mode=False,
    carrying=False,
):
    goal_angle = degrees(atan2(target[1] - pos[1], target[0] - pos[0]))
    dist_now = dist(pos, target)
    current_clearance = min(table.clearances(pos))
    eval_step = min(field.cell_size_mm, step_limit_mm) if relaxed else field.cell_size_mm
    min_travel = RELAXED_MIN_TRAVEL_MM if relaxed else MIN_STEP_TRAVEL_MM
    front_extent = CARRY_FRONT_MM if carrying else FRONT_MM
    extra_clearance = 0.0 if relaxed else PAWN_PLAN_EXTRA_MM
    pawn_lookahead = step_limit_mm + front_extent + (2.0 if relaxed else 6.0)
    cube_close_base = CUBE_CLOSE_CLEARANCE_MM + (
        CARRY_CUBE_CLOSE_EXTRA_MM if carrying else 0.0
    )
    cube_lookahead = (
        step_limit_mm
        + front_extent
        + (cube_close_base if relaxed else CUBE_AVOID_CLEARANCE_MM)
    )
    pawn_min_clear = PAWN_CLEARANCE_MM + extra_clearance
    cube_min_clear = (
        cube_close_base + 4.0
        if relaxed
        else CUBE_AVOID_CLEARANCE_MM + extra_clearance
    )

    candidate_angles = [
        _wrap_deg(goal_angle + offset)
        for offset in (
            0.0, 22.5, -22.5, 45.0, -45.0, 67.5, -67.5, 90.0, -90.0,
            112.5, -112.5, 135.0, -135.0, 157.5, -157.5, 180.0,
        )
    ]

    scored = []
    max_pheromone = 0.0

    for ang in candidate_angles:
        rad = radians(ang)
        nx = pos[0] + eval_step * cos(rad)
        ny = pos[1] + eval_step * sin(rad)
        next_clearance = min(table.clearances((nx, ny)))

        moving_inward = next_clearance > current_clearance + 2.0
        if next_clearance <= inset and not moving_inward:
            continue

        if carrying:
            if not _carry_pose_is_clear(table, inset, (nx, ny), ang):
                continue
            cube_edge = table.approaching_edge(
                _ahead(pos, ang, CARRY_OFFSET_MM),
                ang,
                inset_mm=CARRY_EDGE_MARGIN_MM,
            )
            if cube_edge.travel_mm < min_travel and not moving_inward:
                continue

        edge = table.approaching_edge(pos, ang, inset_mm=inset)
        if edge.travel_mm < min_travel and not moving_inward:
            continue

        if blocking_pawn(pos, ang, pawns, pawn_lookahead) is not None:
            continue

        if _blocking_cube(pos, ang, cube_obstacles, cube_lookahead, carrying=carrying) is not None:
            continue

        turn_plan = _plan_safe_turn(
            pos,
            current_heading_deg,
            ang,
            pawns,
            cube_obstacles,
            carrying=carrying,
            relaxed=relaxed,
            table=table,
            inset=inset,
        )
        if turn_plan is False:
            continue

        if any(
            _obstacle_clearance((nx, ny), ang, pawn, carrying=carrying) <= pawn_min_clear
            for pawn in pawns
        ):
            continue

        if any(
            _obstacle_clearance((nx, ny), ang, cube, carrying=carrying) <= cube_min_clear
            for cube in cube_obstacles
        ):
            continue

        cell = field.world_to_cell(nx, ny)
        blocked_penalty = 0.05 if field.is_blocked_cell(cell) else 1.0
        progress = (dist_now - dist((nx, ny), target)) / max(eval_step, 1.0)
        revisit_penalty = 0.30 if cell in recent_cells[-4:] else 1.0
        turn_penalty = abs(angle_difference(ang, current_heading_deg)) / 180.0
        inward_bonus = 1.5 if (current_clearance <= inset + 8.0 and moving_inward) else 1.0

        if direct_mode:
            score = (
                max(0.15, progress + 1.15) - 0.10 * turn_penalty
            ) * blocked_penalty * inward_bonus
        else:
            nx2 = pos[0] + field.cell_size_mm * 1.9 * cos(rad)
            ny2 = pos[1] + field.cell_size_mm * 1.9 * sin(rad)
            cell2 = field.world_to_cell(nx2, ny2)
            p1 = field.get_value(layer_name, cell)
            p2 = (
                0.0
                if field.is_blocked_cell(cell2)
                or min(table.clearances((nx2, ny2))) <= inset
                else field.get_value(layer_name, cell2)
            )
            pheromone = p1 + 0.55 * p2
            max_pheromone = max(max_pheromone, pheromone)

            score = (
                (1.0 + pheromone * 2.8) * max(0.15, progress + 1.15)
                - 0.15 * turn_penalty
            ) * revisit_penalty * blocked_penalty * inward_bonus
        scored.append((max(0.001, score), ang, turn_plan))

    if not scored:
        return None

    scored.sort(key=lambda item: item[0], reverse=True)

    if direct_mode or relaxed or max_pheromone >= 1.5:
        if direct_mode or relaxed or random.random() >= EXPLORATION_RATE:
            return scored[0][1], scored[0][2]
        top = scored[:3]
        picked = random.choices(top, weights=[item[0] for item in top], k=1)[0]
        return picked[1], picked[2]

    if random.random() < 0.85:
        return scored[0][1], scored[0][2]
    top = scored[: min(3, len(scored))]
    picked = random.choice(top)
    return picked[1], picked[2]


def _advance_step(
    robot,
    read,
    state,
    table,
    inset,
    step_limit_mm,
    *,
    speed,
    get_pawns,
    get_cubes,
    vision_ready,
    on_vision_stop,
    carrying=False,
    stop_on_cube=None,
):
    start_pos = state.position
    start_clearance = min(table.clearances(start_pos))
    checkpoint = state.position
    next_check = 0.0
    moving = False
    moved_any = False
    front_extent = CARRY_FRONT_MM if carrying else FRONT_MM
    close_cube_thresh = CUBE_CLOSE_CLEARANCE_MM + (
        CARRY_CUBE_CLOSE_EXTRA_MM if carrying else 0.0
    )
    pawn_lookahead = step_limit_mm + front_extent
    cube_lookahead = step_limit_mm + front_extent + close_cube_thresh
    close_pawn_thresh = PAWN_CLEARANCE_MM + 2.0

    while True:
        if not vision_ready():
            state = _wait_for_vision(
                robot,
                read,
                state,
                vision_ready,
                on_vision_stop,
                keep_lift=carrying,
            )
            checkpoint = state.position
            moving = False

        if stop_on_cube is not None and stop_on_cube(state):
            break

        if dist(state.position, start_pos) >= step_limit_mm:
            break

        cur_clearance = min(table.clearances(state.position))
        edge = table.approaching_edge(
            state.position, state.heading_deg, inset_mm=inset
        )
        if edge.travel_mm <= EDGE_STOP_MARGIN_MM and cur_clearance <= start_clearance + 1.0:
            break

        if carrying:
            cube = _ahead(state.position, state.heading_deg, CARRY_OFFSET_MM)
            cube_edge = table.approaching_edge(
                cube, state.heading_deg, inset_mm=CARRY_EDGE_MARGIN_MM
            )
            if cube_edge.travel_mm <= STOP_MARGIN_MM:
                break

        pawns = get_pawns()
        cubes = get_cubes()
        if (
            blocking_pawn(
                state.position,
                state.heading_deg,
                pawns,
                pawn_lookahead,
            )
            is not None
            or _blocking_cube(
                state.position,
                state.heading_deg,
                cubes,
                cube_lookahead,
                carrying=carrying,
            )
            is not None
            or _nearest_close_obstacle(
                state.position,
                state.heading_deg,
                pawns,
                close_pawn_thresh,
                cubes,
                close_cube_thresh,
                carrying=carrying,
            )
            is not None
        ):
            break

        now = monotonic()
        if not moving:
            robot.drive_wheels(speed, speed)
            next_check = now + PROGRESS_CHECK_SECONDS
            moving = True
            moved_any = True
        elif now >= next_check:
            if dist(state.position, checkpoint) < MIN_PROGRESS_MM:
                raise RuntimeError("前進中にCozmoの位置が変わりません。")
            checkpoint = state.position
            next_check = now + PROGRESS_CHECK_SECONDS

        state = read()

    if carrying:
        robot.drive_wheels(0.0, 0.0)
    else:
        robot.stop_all_motors()
    if moved_any:
        state = wait_for_braking(read)
    return state, dist(state.position, start_pos) >= 8.0


def _wrap_deg(angle):
    return (angle + 180.0) % 360.0 - 180.0