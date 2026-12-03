"""実行モードと学習マップを選び、Cozmoに接続する。"""

from functools import partial

from algorithm.mapping.drive_map import DriveMap
from data.roaming_map_files import MAP_DIRECTORY, list_records


COZMO_SSID = "Cozmo_42A832"  # 使用するCozmo本体のWi-Fi名に合わせる。


def main():
    try:
        while True:
            print(
                "\n1. マッピング"
                "\n3. 自律探索＋キューブ自動回収・フェロモン運搬（ポーン回避・角3点タッチ補正）"
                "\n0. 終了"
            )
            mode = _choose_number("0・1・3 のいずれかを入力してください > ", (0, 1, 3))
            if mode == 0:
                return 0

            drive_map = None
            if mode == 1:
                print("長方形の机の中央付近で、Cozmoを最初に測る辺へほぼ直角に向けてください。")
                print("開始位置と向きに印を付け、段差を検知できる落下防止ガードを設置してください。")
            else:
                drive_map = _select_drive_map()
                if drive_map is None:
                    continue
                print(
                    "接続後、マップ上の初期位置1〜4から角を選び、"
                    "Cozmoをマーカーの位置に矢印と同じ外向きで置いてください。"
                    "準備ができたら運搬先（Goal）を左クリックします。"
                )

            input("準備できたらEnterキーで接続します > ")
            from connect.network_check import run

            return run(
                COZMO_SSID,
                partial(
                    _start_mode,
                    mode=mode,
                    drive_map=drive_map,
                ),
            )
    except (EOFError, KeyboardInterrupt):
        print("\nプログラムを終了します。")
        return 0
    except (OSError, ImportError) as error:
        print(f"起動できませんでした。{error}")
        return 1


def _select_drive_map():
    records = list_records(MAP_DIRECTORY)
    if not records:
        print("学習マップがありません。1. マッピングで記録してください。")
        return None

    while True:
        if len(records) == 1:
            record = records[0]
        else:
            print("\n使用する学習マップを選んでください。")
            for index, record in enumerate(records, start=1):
                print(f"{index}. {record.date_label}  {record.path.name}")
            print("0. モード選択に戻る")
            choice = _choose_number("マップの番号を入力してください > ", range(len(records) + 1))
            if choice == 0:
                return None
            record = records[choice - 1]

        try:
            drive_map = DriveMap(record.path)
        except (OSError, ValueError, OverflowError) as error:
            print(f"{record.path.name} は実走行に使えません。{error}")
            if len(records) == 1:
                return None
            continue

        print(f"使用するマップ {record.path.name}")
        return drive_map


def _choose_number(prompt, choices):
    while True:
        choice = input(prompt).strip()
        try:
            number = int(choice)
        except ValueError:
            number = -1
        if number in choices:
            return number
        print("表示されている番号を入力してください。")


def _start_mode(robot, *, mode, drive_map):
    from telecommunication.config import TELECOM_CONFIG

    if mode == 1:
        from algorithm.mapping.map_view import show_measurement_map
        from algorithm.mapping.table_measurement import MeasurementMap, measure_table
        from telecommunication.session import EncounterCommSession

        map_data = MeasurementMap()
        with EncounterCommSession(
            robot, config=TELECOM_CONFIG, map_data=map_data, track_camera=False
        ):
            show_measurement_map(map_data, partial(measure_table, robot, map_data))
        return

    from algorithm.mapped_driving import MIN_SENSOR_CLEARANCE_MM, TURN_MARGIN_MM
    from algorithm.mapping.corner_calibration import corner_start_poses
    from algorithm.virtual_pheromones.pheromone_field import PheromoneField
    from algorithm.virtual_pheromones.pheromone_navigation import (
        drive_with_pheromones,
    )
    from camera.camera_movie import show_camera
    from camera.pawn_detection import PawnCamera

    read_calibration = getattr(robot, "read_camera_calibration", None)
    if read_calibration is not None:
        read_calibration(timeout=2.0)

    pawn_camera = PawnCamera()
    inset = MIN_SENSOR_CLEARANCE_MM + drive_map.sensor_forward_mm + TURN_MARGIN_MM
    start_corners = corner_start_poses(drive_map.table, inset)
    pheromone_field = PheromoneField(
        table=drive_map.table,
        inset_mm=inset,
        cell_size_mm=TELECOM_CONFIG.pheromone_cell_mm,
        start_mm=None,
        load_existing=TELECOM_CONFIG.load_saved_pheromone,
    )
    drive = partial(
        drive_with_pheromones,
        drive_map=drive_map,
        pheromone_field=pheromone_field,
        pawn_camera=pawn_camera,
    )

    show_camera(
        robot,
        drive=drive,
        show_map=True,
        telecom_config=TELECOM_CONFIG,
        map_data=drive_map,
        pawn_camera=pawn_camera,
        pheromone_field=pheromone_field,
        start_corners=start_corners,
    )
