"""机の角（正面の辺2点＋左側の辺1点）に段差センサーを当てて位置と角度を補正する。"""

from math import atan2, degrees, dist
from time import monotonic

from algorithm.mapping.drive_limits import heading_vector, rotate_point
from algorithm.mapping.measurement_geometry import angle_error
from algorithm.mapping.measurement_motion import SENSOR_FORWARD_MM, MeasurementMotion
from algorithm.pawn_avoidance import HALF_WIDTH_MM, PAWN_CLEARANCE_MM


PREFERRED_CORNER_MARGIN_MM = 150.0
MIN_CORNER_EXTRA_MM = 45.0
SAFE_TARGET_EXTRA_MM = 25.0
MAX_RETURN_SHIFT_MM = 120.0
MAX_ANGLE_CORRECTION_DEG = 25.0
FRONT_SECOND_BACKOFF_MM = 75.0
FRONT_LATERAL_STEP_MM = 70.0
CLIFF_CLEAR_BACKOFF_MM = 45.0
PAWN_CORRIDOR_MARGIN_MM = 12.0
FINAL_APPROACH_THRESHOLD_MM = 15.0
MAX_FINAL_APPROACH_MM = 90.0
FINAL_ADJUST_DEADBAND_MM = 5.0
MAX_FINAL_ADJUST_MM = 45.0


def corner_start_pose(table, inset_mm, sensor_forward_mm):
    """基準辺（u_max）と左辺（v_max）の角から内側へ入った開始位置・方位・後退量を返す。"""
    max_half = min(table.width, table.depth) / 2.0 - 10.0
    min_margin = inset_mm + MIN_CORNER_EXTRA_MM
    margin = min(PREFERRED_CORNER_MARGIN_MM, max_half)
    margin = max(min_margin, margin) if max_half >= min_margin else max(inset_mm + 15.0, max_half)

    start_u = table.u_max - margin
    start_v = table.v_max - margin
    start_pos = rotate_point((start_u, start_v), table.angle_deg)

    front_heading = table.angle_deg
    left_heading = _wrap_deg(table.angle_deg + 90.0)
    backoff_mm = max(inset_mm + 20.0, margin - sensor_forward_mm)
    return start_pos, front_heading, left_heading, backoff_mm, margin


def clamp_safe_target(point, table, inset_mm):
    """目標座標が机の安全エリア内に収まるようクランプする。"""
    min_clear = inset_mm + SAFE_TARGET_EXTRA_MM
    u, v = rotate_point(point, -table.angle_deg)
    u = min(table.u_max - min_clear, max(table.u_min + min_clear, u))
    v = min(table.v_max - min_clear, max(table.v_min + min_clear, v))
    return rotate_point((u, v), table.angle_deg)


def calibrate_at_corner(
    robot,
    read_mapped,
    adjust_map_transform,
    drive_map,
    inset_mm,
    *,
    get_target_pos=None,
    pawns=(),
    initial=False,
):
    """
    正面の辺2点（u_max）で角度とu方向を補正し、左の辺1点（v_max）でv方向を補正して、
    目標位置（起動時は手置き位置）と正面方位へ整列する。
    成功時は確定した目標位置 (x, y)、スキップ時は None を返す。
    """
    table = drive_map.table
    default_pos, front_heading, left_heading, backoff_mm, margin = corner_start_pose(
        table, inset_mm, drive_map.sensor_forward_mm
    )
    right_heading = _wrap_deg(front_heading - 90.0)

    def current_target():
        raw_target = default_pos if get_target_pos is None else get_target_pos()
        return clamp_safe_target(raw_target, table, inset_mm)

    state = read_mapped()
    if state.cliff_detected:
        print("⚠️ 段差を検知しているため3点タッチ位置補正をスキップします。")
        return None

    if pawns and _pawns_block_corner_calibration(
        state.position, table, margin, pawns
    ):
        print("⚠️ 角付近にポーンがあるため3点タッチ位置補正をスキップします。")
        return None

    sensor_delta = drive_map.sensor_forward_mm - SENSOR_FORWARD_MM
    motion = MeasurementMotion(robot, read_mapped)

    phase = "起動前" if initial else "帰還時"
    print(f"🧭 [{phase}] 机の角（正面2点→左1点）で位置・角度を補正します...")

    # --- 1. 正面の辺 1点目 (p1) ---
    if abs(angle_error(front_heading, state.heading_deg)) > 1.5:
        motion.rotate_to(front_heading)
    p1 = _adjust_sensor_offset(motion.probe(front_heading), front_heading, sensor_delta)
    _wait_still(read_mapped, 0.20)

    # 少し後退して右（机の内側方向）へ70mmずれ、正面の辺 2点目 (p2) を測る
    motion.move(front_heading, -FRONT_SECOND_BACKOFF_MM, position_tolerance=3.0)
    motion.rotate_to(right_heading)
    motion.move(right_heading, FRONT_LATERAL_STEP_MM, position_tolerance=3.0)
    motion.rotate_to(front_heading)
    p2 = _adjust_sensor_offset(motion.probe(front_heading), front_heading, sensor_delta)
    _wait_still(read_mapped, 0.25)

    # --- 2. p2→p1 の向きから角度ズレ (d_rot) を計算して補正 ---
    d_rot = 0.0
    if dist(p1, p2) >= 40.0:
        measured_v_deg = degrees(atan2(p1[1] - p2[1], p1[0] - p2[0]))
        d_rot = angle_error(left_heading, measured_v_deg)
        if abs(d_rot) > MAX_ANGLE_CORRECTION_DEG:
            print(
                f"⚠️ 角度ズレ({d_rot:+.1f}°)が大きすぎるため誤検知とみなし角度補正をスキップします。"
            )
            d_rot = 0.0
        elif abs(d_rot) > 0.3:
            adjust_map_transform(d_rot=d_rot, pivot_mapped=p2)

    # --- 3. 角度補正後の p2 から正面方向 (u) のズレを補正 ---
    u_meas, _ = rotate_point(p2, -table.angle_deg)
    du = table.u_max - u_meas
    if not initial and abs(du) > MAX_RETURN_SHIFT_MM:
        print(
            f"⚠️ 正面辺のズレ({du:+.1f}mm)が大きすぎるため誤検知とみなし補正を中断します。"
        )
        motion.move(read_mapped().heading_deg, -backoff_mm)
        return None

    dx_u, dy_u = rotate_point((du, 0.0), table.angle_deg)
    adjust_map_transform(dx=dx_u, dy=dy_u)

    # まず今の向きのまま段差から安全に離脱し、正しい正面方位へ向き直してから目標ラインへ下がる
    cur_heading = read_mapped().heading_deg
    motion.move(cur_heading, -CLIFF_CLEAR_BACKOFF_MM, position_tolerance=3.0)
    motion.rotate_to(front_heading)

    target_pos = current_target()
    u_target, _ = rotate_point(target_pos, -table.angle_deg)
    u_now, _ = rotate_point(_wait_still(read_mapped, 0.15).position, -table.angle_deg)
    delta_u = u_target - u_now
    if abs(delta_u) > 3.0:
        motion.move(front_heading, delta_u, position_tolerance=2.0)

    # --- 4. 左側の辺 (v = v_max) を検知して v 方向のズレを補正 ---
    motion.rotate_to(left_heading)
    left_edge = _adjust_sensor_offset(motion.probe(left_heading), left_heading, sensor_delta)
    _wait_still(read_mapped, 0.25)
    _, v_meas = rotate_point(left_edge, -table.angle_deg)
    dv = table.v_max - v_meas

    if not initial and abs(dv) > MAX_RETURN_SHIFT_MM:
        print(
            f"⚠️ 左辺のズレ({dv:+.1f}mm)が大きすぎるため誤検知とみなしv方向補正を中断します。"
        )
        motion.move(left_heading, -backoff_mm)
        motion.rotate_to(front_heading)
        return None

    dx_v, dy_v = rotate_point((0.0, dv), table.angle_deg)
    adjust_map_transform(dx=dx_v, dy=dy_v)

    # 完全に確定した目標位置 (u_target, v_target) のラインまで後退する
    target_pos = current_target()
    u_target, v_target = rotate_point(target_pos, -table.angle_deg)
    _, v_after_probe = rotate_point(_wait_still(read_mapped, 0.15).position, -table.angle_deg)
    retreat_v = max(inset_mm + 15.0, v_after_probe - v_target)
    motion.move(left_heading, -retreat_v, position_tolerance=2.0)

    # --- 5. 正面方位へ整列し、ズレが残っていれば前進アプローチまたは前後微調整で詰める ---
    motion.rotate_to(front_heading)
    pos_now = _wait_still(read_mapped, 0.15).position
    remaining = dist(pos_now, target_pos)
    if FINAL_APPROACH_THRESHOLD_MM < remaining <= MAX_FINAL_APPROACH_MM:
        heading_to_target = degrees(
            atan2(target_pos[1] - pos_now[1], target_pos[0] - pos_now[0])
        )
        motion.rotate_to(heading_to_target)
        pos_now = _wait_still(read_mapped, 0.10).position
        move_dist = dist(pos_now, target_pos)
        if move_dist > 5.0:
            motion.move(heading_to_target, move_dist, position_tolerance=2.0)
        motion.rotate_to(front_heading)
    else:
        u_final, _ = rotate_point(pos_now, -table.angle_deg)
        u_err = u_target - u_final
        if FINAL_ADJUST_DEADBAND_MM < abs(u_err) <= MAX_FINAL_ADJUST_MM:
            motion.move(front_heading, u_err, position_tolerance=2.0)
            motion.rotate_to(front_heading)

    final_state = _wait_still(read_mapped, 0.15)
    u_end, v_end = rotate_point(final_state.position, -table.angle_deg)
    err_mm = dist(final_state.position, target_pos)
    print(
        f"✅ [{phase}] 位置・角度補正完了: "
        f"角度 {d_rot:+.1f}° / 正面 {du:+.1f}mm / 左 {dv:+.1f}mm"
    )
    print(
        f"   現在地: 正面辺から {table.u_max - u_end:.0f}mm / "
        f"左辺から {table.v_max - v_end:.0f}mm (目標との誤差 {err_mm:.1f}mm)"
    )
    return target_pos


def _wait_still(read_mapped, seconds):
    deadline = monotonic() + seconds
    state = read_mapped()
    while monotonic() < deadline:
        state = read_mapped()
    return state


def _adjust_sensor_offset(edge_point, heading_deg, sensor_delta_mm):
    if abs(sensor_delta_mm) < 1e-6:
        return edge_point
    dx, dy = heading_vector(heading_deg)
    return (
        edge_point[0] + sensor_delta_mm * dx,
        edge_point[1] + sensor_delta_mm * dy,
    )


def _pawns_block_corner_calibration(position, table, margin, pawns):
    """現在地→正面辺(2点分)、後退後→左辺の移動帯にポーンがあるか調べる。"""
    u_cur, v_cur = rotate_point(position, -table.angle_deg)
    u_after_back = table.u_max - margin
    corridor_half = HALF_WIDTH_MM + PAWN_CLEARANCE_MM + PAWN_CORRIDOR_MARGIN_MM

    for pawn in pawns:
        pu, pv = rotate_point(pawn, -table.angle_deg)
        if min(u_cur, u_after_back) - 40.0 <= pu <= table.u_max + 20.0:
            if (v_cur - FRONT_LATERAL_STEP_MM - corridor_half) <= pv <= (v_cur + corridor_half):
                return True
        if min(v_cur - FRONT_LATERAL_STEP_MM, table.v_max - margin) - 40.0 <= pv <= table.v_max + 20.0:
            if abs(pu - u_after_back) <= corridor_half:
                return True
    return False


def _wrap_deg(angle):
    return (angle + 180.0) % 360.0 - 180.0