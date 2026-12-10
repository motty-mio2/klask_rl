import onnxruntime as ort
import numpy as np
import os
import sys

# src/klask_rl にパスが通っている前提
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config

def main() -> None:
    onnx_path = sys.argv[1] if len(sys.argv) > 1 else "models/klask_ppo_selfplay.onnx"
    
    if not os.path.exists(onnx_path):
        print(f"Error: {onnx_path} not found. Please run training first.")
        return

    # ONNX Runtime セッションの作成
    # CPU で実行
    providers = ["CPUExecutionProvider"]
    session = ort.InferenceSession(onnx_path, providers=providers)

    # 入出力名の取得
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    print(f"Inference using {onnx_path}")
    print(f"Input name: {input_name}")
    print(f"Output name: {output_name}")
    print(f"Expected observation dimension: {config.OBS_DIM}")

    # サンプル入力の作成 (バッチサイズ1, 観測値 12次元)
    # [own_pos(2), own_vel(2), ball_pos(2), ball_vel(2), angle_own_ball_goal, dist_ball_own_goal, dist_ball_other_goal, dist_ball_own]
    own_pos = np.array([0.0, -0.105], dtype=np.float32)
    own_vel = np.array([0.0, 0.0], dtype=np.float32)
    ball_pos = np.array([0.05, -0.02], dtype=np.float32)
    ball_vel = np.array([0.0, -0.2], dtype=np.float32)
    own_goal = np.array(config.PLAYER_GOAL[:2], dtype=np.float32)
    other_goal = np.array(config.OPPONENT_GOAL[:2], dtype=np.float32)

    v_own_ball = ball_pos - own_pos
    v_own_goal = other_goal - own_pos
    cos_th = np.clip(
        np.dot(v_own_ball, v_own_goal) / (np.linalg.norm(v_own_ball) * np.linalg.norm(v_own_goal) + 1e-8),
        -1.0,
        1.0,
    )
    angle_own_ball_goal = float(np.arccos(cos_th))
    dist_ball_own_goal = float(np.linalg.norm(ball_pos - own_goal))
    dist_ball_other_goal = float(np.linalg.norm(ball_pos - other_goal))
    dist_ball_own = float(np.linalg.norm(v_own_ball))

    sample_obs = np.array([[
        own_pos[0], own_pos[1],
        own_vel[0], own_vel[1],
        ball_pos[0], ball_pos[1],
        ball_vel[0], ball_vel[1],
        angle_own_ball_goal,
        dist_ball_own_goal,
        dist_ball_other_goal,
        dist_ball_own,
    ]], dtype=np.float32)

    # 推論実行
    # outputs[0] に速度指令 [vx_norm, vy_norm] が返る
    outputs = session.run([output_name], {input_name: sample_obs})
    action = outputs[0]

    print("\nSample Observation: ", sample_obs[0])
    print("Predicted Action (Velocity Command [-1, 1]): ", action[0])

if __name__ == "__main__":
    main()

