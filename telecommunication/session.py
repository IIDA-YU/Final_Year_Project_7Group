"""相互通信サーバー・ArUco検知・フェロモン共有・空きCozmoへのキューブ通知を管理する。"""

import threading
import time

from camera.aruco_tracker import ArucoCoordinateTracker
from telecommunication.config import TELECOM_CONFIG
from telecommunication.coordinate_sender import CoordinateSender
from telecommunication.pc_communication import CoordCommunication


# 相手PCが未起動（1台運用）のときに自動送信を休止する待機秒数（段階的に延長）
_RETRY_BACKOFF_SECONDS = (60.0, 180.0, 600.0)


class EncounterCommSession:
    """with ブロックの間だけ相互通信関連モジュールを起動し、終了時にすべて停止する。"""

    def __init__(
        self,
        robot,
        config=None,
        map_data=None,
        *,
        track_camera=True,
        pheromone_field=None,
    ):
        self.robot = robot
        self.config = config if config is not None else TELECOM_CONFIG
        self.map_data = map_data
        self.track_camera = track_camera
        self.pheromone_field = pheromone_field
        self.comm = None
        self.aruco_tracker = None
        self.coord_sender = None
        self._dispatch_lock = threading.Lock()
        self._dispatching = False
        self._last_dispatch_at = 0.0
        self._peer_fail_counts = {}
        self._peer_retry_after = {}

    def get_my_pose(self):
        """マップ座標と、有効な場合はフェロモン（最短経路）・ポーン・共有キューブ情報を返す。"""
        x, y = 0.0, 0.0
        if self.map_data is not None:
            try:
                _, _, pose, _ = self.map_data.snapshot()
                if pose is not None:
                    x, y = float(pose[0]), float(pose[1])
            except Exception:
                pass
        elif getattr(self.robot, "pose", None) is not None:
            x = float(self.robot.pose.position.x)
            y = float(self.robot.pose.position.y)

        extra = {}
        if self.pheromone_field is not None:
            pawns = ()
            if self.map_data is not None and hasattr(self.map_data, "pawn_positions"):
                pawns = self.map_data.pawn_positions()
            extra = self.pheromone_field.export_packet_data(pawns=pawns)

        return {
            "id": self.config.robot_id,
            "x": x,
            "y": y,
            "extra": extra,
        }

    def _reset_peer_backoff(self):
        """相手機体との通信が成立したら、自動共有の休止状態を即解除する。"""
        with self._dispatch_lock:
            self._peer_fail_counts.clear()
            self._peer_retry_after.clear()

    def _on_receive_peer_info(self, peer_id, msg):
        """相手から受け取ったフェロモン・障害物ポーン・キューブ回収分担情報を統合する。"""
        if self.pheromone_field is None:
            return
        if peer_id == self.config.robot_id:
            return

        self._reset_peer_backoff()

        extra = msg.get("extra")
        if not isinstance(extra, dict):
            return
        _, peer_pawns = self.pheromone_field.merge_packet_data(
            extra, sender_id=peer_id
        )

        # DriveMap.record_pawns 側で75mm以内の重複は自動統合される
        if (
            peer_pawns
            and self.map_data is not None
            and hasattr(self.map_data, "record_pawns")
        ):
            self.map_data.record_pawns(peer_pawns)

    def _collect_targets(self):
        local_bt = CoordCommunication._local_bt_addr
        local_ip = self.comm.get_local_ip()
        seen = set()
        bt_targets = []
        ip_targets = []

        for addr in (self.config.target_addr_dict or {}).values():
            if not isinstance(addr, str) or not addr.strip():
                continue
            if CoordCommunication._is_bluetooth_addr(addr):
                norm = CoordCommunication._normalize_bt_addr(addr)
                if norm == local_bt or norm in seen:
                    continue
                seen.add(norm)
                bt_targets.append(norm)
            else:
                clean = addr.strip()
                if clean in ("127.0.0.1", local_ip) or clean in seen:
                    continue
                seen.add(clean)
                ip_targets.append(clean)

        # Cozmo接続中はWi-Fiが塞がるためBluetooth宛先を優先して通知する
        return bt_targets + ip_targets

    def dispatch_pending_cubes(self, *, force=False):
        """
        余剰キューブが見つかったとき、登録済みの相手PCへ非同期で直接通知する。
        相手PCが未起動のときは自動で休止し、2台目から通信が入ると自動再開する。
        """
        if (
            not getattr(self.config, "instant_cube_dispatch", True)
            or self.comm is None
            or self.pheromone_field is None
        ):
            return

        now = time.monotonic()
        min_interval = 2.0 if force else 10.0
        with self._dispatch_lock:
            if self._dispatching or (now - self._last_dispatch_at < min_interval):
                return
            all_targets = self._collect_targets()
            ready_targets = [
                addr
                for addr in all_targets
                if now >= self._peer_retry_after.get(addr, 0.0)
            ]
            if not ready_targets:
                return
            self._dispatching = True
            self._last_dispatch_at = now

        def _worker():
            try:
                for target_addr in ready_targets:
                    if not self.comm.running:
                        break
                    if not self.pheromone_field.has_pending_cubes():
                        break
                    pose_info = self.get_my_pose()
                    reply = self.comm.exchange_data(
                        target_ip=target_addr,
                        x=pose_info["x"],
                        y=pose_info["y"],
                        robot_id=self.config.robot_id,
                        extra_data=pose_info["extra"],
                        quiet_on_error=True,
                    )
                    with self._dispatch_lock:
                        if reply:
                            self._peer_fail_counts.pop(target_addr, None)
                            self._peer_retry_after.pop(target_addr, None)
                        else:
                            fails = self._peer_fail_counts.get(target_addr, 0) + 1
                            self._peer_fail_counts[target_addr] = fails
                            wait_sec = _RETRY_BACKOFF_SECONDS[
                                min(fails - 1, len(_RETRY_BACKOFF_SECONDS) - 1)
                            ]
                            self._peer_retry_after[target_addr] = (
                                time.monotonic() + wait_sec
                            )
                            if fails == 1:
                                print(
                                    f"ℹ️ 相手PC ({target_addr}) が未起動のため共有通知を自動休止します"
                                    "（2台目が起動すると自動再開）。"
                                )
            finally:
                with self._dispatch_lock:
                    self._dispatching = False

        threading.Thread(
            target=_worker, name="CubeDispatcher", daemon=True
        ).start()

    def __enter__(self):
        self.comm = CoordCommunication(
            port=self.config.listen_port,
            bt_channel=self.config.bt_channel,
            robot_id=self.config.robot_id,
            get_local_info_cb=self.get_my_pose,
            on_receive_info_cb=self._on_receive_peer_info,
        )
        CoordCommunication.register_robot_context(cli=self.robot)
        if self.pheromone_field is not None:
            self.pheromone_field.set_robot_id(self.config.robot_id)
            self.pheromone_field.set_dispatch_callback(self.dispatch_pending_cubes)

        threading.Thread(
            target=self.comm.start_server,
            name="CoordinateReceiver",
            daemon=True,
        ).start()
        time.sleep(0.3)

        if self.track_camera:
            self.start_tracking()

        if self.config.periodic_target_addr:
            self.coord_sender = CoordinateSender(
                cli=self.robot,
                target_ip=self.config.periodic_target_addr,
                robot_id=self.config.robot_id,
                interval=self.config.periodic_interval_sec,
                get_pose_cb=self.get_my_pose,
                comm=self.comm,
            )
            self.coord_sender.start()

        return self

    def start_tracking(self):
        if self.aruco_tracker is None:
            self.aruco_tracker = ArucoCoordinateTracker(
                cli=self.robot,
                target_ip_dict=self.config.target_addr_dict,
                comm=self.comm,
                robot_id=self.config.robot_id,
                cooldown_sec=self.config.cooldown_sec,
                get_pose_cb=self.get_my_pose,
                marker_real_size_mm=self.config.marker_real_size_mm,
                focal_length_px=self.config.focal_length_px,
                encounter_dist_max_mm=self.config.encounter_dist_max_mm,
            )
        self.aruco_tracker.start()

    def stop_tracking(self):
        if self.aruco_tracker is not None:
            self.aruco_tracker.stop()

    def draw_on_image(self, frame):
        if self.aruco_tracker is not None:
            return self.aruco_tracker.draw_on_image(frame)
        return frame

    def __exit__(self, exc_type, exc_value, traceback):
        if self.pheromone_field is not None:
            self.pheromone_field.set_dispatch_callback(None)
        if self.coord_sender is not None:
            try:
                self.coord_sender.stop()
            except Exception:
                pass
        try:
            self.stop_tracking()
        except Exception:
            pass
        if self.comm is not None:
            try:
                self.comm.stop()
            except Exception:
                pass