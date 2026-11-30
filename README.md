# Final_Year_Project_7Group

## Cozmoの机上走行

Windowsで `python main.py` を実行します。接続先のWi-Fi名は `cozmo_app.py` の `COZMO_SSID` に設定します。

1. **マッピング**。長方形の机の中央付近で、Cozmoを最初に測る辺へほぼ直角に向け、開始位置と向きに印を付けます。段差センサーが縁を検知できるように落下防止ガードを設置し、走行を見守ってください。基準辺を②→①→③の順で計測し、その直線を基準に残りの3辺を④→⑤→⑥の順で計測します。完了時に既存形式のJSONが `data/roaming_maps/` に自動保存されます。マップ画面で推定した4辺と寸法を確認し、QまたはEscで終了します。途中で中止した計測は保存されません。
2. **実走行試験**。学習マップが複数ある場合は、使うJSONを番号で選びます。Cozmoをそのマップの開始位置と向きに合わせ、Enterを押します。4辺の推定がそろった長方形の机のマップが必要です。

接続後、マッピングでは `Cozmo Camera` の `ON` または `OFF` で計測を開始します。実走行試験では、マップの `Start cube` を押してキューブのおおよその位置をクリックし、カメラを `ON` にすると走行を開始します。

実走行では、Power Cubeを検知すると短い前進と再検知を繰り返し、機体中心からキューブ中心まで約95 mmの位置に接近します。次に、接近側から確認できた純正マーカー付きの側面を1面選びます。その面の正面へ移動し、キューブ中心まで約95 mmで向きと位置を確認して停止します。マーカーを確認できない場合や、安全な経路が取れない場合は停止します。段差を検知した場合、接近中にキューブを見失った場合、カメラをOFFにした場合も停止します。推定したStart座標は実行中のマップに反映します。

カメラを `ON` にすると、チェスの駒（`best_chess_4.0.pt`）とPower Cube（`best_powercube.pt`）の検知枠・ラベル・信頼度を表示します。実走行試験でのヘッドの目標角度は `algorithm/mapped_driving.py` の `CUBE_CAMERA_PITCH_RAD` で調整できます。目標角度に届かない場合も試験は続行します。位置推定には画像の受信時に取得した角度を使います。

起動時の位置合わせは机に付けた印が基準です。以前のJSONでは、マッピング時の最初の直進から向きを推定します。別の机を使う場合や開始位置・向きが分からない場合は、マッピングからやり直してください。

6点計測では、段差を検知する直前と直後の中間位置にセンサーの前方オフセットを加えて、縁の位置を推定します。前方オフセットの初期値は添付プログラムと同じ暫定値の17.5 mmで、`algorithm/mapping/measurement_motion.py` で調整できます。

### キューブの正面移動を有効にする

純正マーカーの検出には [PyCozmo派生版の `marker_detection`](https://github.com/Kurtisone/pycozmo/blob/821a0ed6d8b30efc7ea83c20e5874cdff969aa75/docs/vision.md#cube-markers) を使用します。既存の実行環境があるPython 3.11以降とGitを使い、プロジェクト用の環境に入れます。

```powershell
python -m venv --system-site-packages .venv
.venv\Scripts\python.exe -m pip install -r requirements-cube-alignment.txt
.venv\Scripts\python.exe main.py
```

従来版のPyCozmoを使う場合は、キューブへの接近まで実行できます。正面移動を試すときは、純正マーカーがカメラから見える向きにキューブを置いてください。
