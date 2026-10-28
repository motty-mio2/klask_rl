import os
from typing import Any

import numpy as np
import torch as th
from env import KlaskEnv
from utils import get_device
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

import config


class SelfPlayCallback(BaseCallback):
    """学習中のモデルを環境の練習相手としてセットするコールバック

    - 環境ごとに独立して練習相手を抽選 (最新 / 過去チェックポイント / ルールベース)
    - 過去チェックポイントは新しいものほど選ばれやすい
    - 勝敗内訳 (ゴール・自滅・タイムアウト) を TensorBoard に記録
    """

    def __init__(self, checkpoint_dir: str = "models/checkpoints", verbose: int = 0) -> None:
        super().__init__(verbose)
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.saved_checkpoints: list[str] = []
        self.latest_path = os.path.join(self.checkpoint_dir, "klask_ppo_model_latest")
        self.next_checkpoint = config.SAVE_CHECKPOINT_STEPS
        self.next_opponent_update = config.OPPONENT_UPDATE_STEPS
        self.rng = np.random.default_rng(0)
        self.outcomes = ["win_goal", "win_klask", "lose_goal", "lose_klask", "timeout", "stalled"]

    def _on_training_start(self) -> None:
        # 最初はルールベース相手と静止相手を混ぜて開始
        n = self.training_env.num_envs
        for i in range(n):
            opp = "heuristic" if i % 2 == 0 else None
            self.training_env.env_method("set_opponent_policy", opp, indices=[i])

    def _sample_opponent(self) -> str:
        r = self.rng.random()
        if r < config.OPPONENT_PROB_HEURISTIC:
            return "heuristic"
        if r < config.OPPONENT_PROB_HEURISTIC + config.OPPONENT_PROB_PAST and self.saved_checkpoints:
            # 新しいチェックポイントほど重みを大きく (線形)
            w = np.arange(1, len(self.saved_checkpoints) + 1, dtype=np.float64)
            return str(self.rng.choice(self.saved_checkpoints, p=w / w.sum()))
        return self.latest_path

    def _on_step(self) -> bool:
        # 0. 勝敗内訳のロギング
        for info in self.locals.get("infos", []):
            if "outcome" in info:
                for o in self.outcomes:
                    self.logger.record_mean(f"selfplay/{o}", float(info["outcome"] == o))
                self.logger.record_mean("selfplay/hits_per_episode", float(info["num_hits"]))

        # 1. 定期的なチェックポイント保存
        if self.num_timesteps >= self.next_checkpoint:
            self.next_checkpoint += config.SAVE_CHECKPOINT_STEPS
            checkpoint_path = os.path.join(self.checkpoint_dir, f"klask_ppo_model_{self.num_timesteps}_steps")
            self.model.save(checkpoint_path)
            self.saved_checkpoints.append(checkpoint_path)
            if self.verbose > 0:
                print(f"\n[SelfPlayCallback] Saved checkpoint to {checkpoint_path}")

        # 2. 定期的に練習相手を更新 (環境ごとに独立に抽選)
        if self.num_timesteps >= self.next_opponent_update:
            self.next_opponent_update += config.OPPONENT_UPDATE_STEPS
            self.model.save(self.latest_path)
            choices = [self._sample_opponent() for _ in range(self.training_env.num_envs)]
            for i, opp in enumerate(choices):
                # サブプロセスにはパスの文字列を転送
                self.training_env.env_method("set_opponent_policy", opp, indices=[i])
            if self.verbose > 0:
                names = [os.path.basename(c) for c in choices]
                print(f"\n[SelfPlayCallback] Opponents: {names}")
        return True


class OnnxablePolicy(th.nn.Module):
    """
    公式ドキュメント推奨のONNX出力用ラッパー。
    不要な分布計算を省き、決定論的な行動出力を保証します。
    """

    def __init__(self, extractor: th.nn.Module, action_net: th.nn.Module) -> None:
        super().__init__()
        self.extractor = extractor
        self.action_net = action_net

    def forward(self, observation: th.Tensor) -> th.Tensor:
        # extractor で特徴量を抽出し、action_net で行動を出力
        # 内部的にはこれが deterministic=True の時の挙動と一致します
        action_hidden, _ = self.extractor(observation)
        return self.action_net(action_hidden)


def train(
    run_name: str = "default",
    total_timesteps: int = config.TOTAL_TIMESTEPS,
    ent_coef: float = config.ENT_COEF,
    num_envs: int = config.NUM_ENVS,
    pretrained_model_path: str | None = None,
) -> None:
    # モデル保存ディレクトリ
    save_dir = "models" if run_name == "default" else os.path.join("models", run_name)
    checkpoint_dir = os.path.join(save_dir, "checkpoints")
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    # 並列環境の構築 (SubprocVecEnv)
    env = make_vec_env(
        KlaskEnv,
        n_envs=num_envs,
        seed=42,
        vec_env_cls=SubprocVecEnv,
    )

    device = get_device()
    print("==========================================")
    print(f" Run Name: {run_name}")
    print(f" Device: {device} | Envs: {num_envs}")
    print(f" Total Timesteps: {total_timesteps:,}")
    print(f" Save Dir: {save_dir}")
    print(f" Entropy Coef: {ent_coef}")
    if pretrained_model_path:
        print(f" Pretrained: {pretrained_model_path} (Fine-tuning)")
    print("==========================================")

    tb_log = f"./klask_tensorboard/{run_name}"

    if pretrained_model_path and (
        os.path.exists(pretrained_model_path)
        or os.path.exists(pretrained_model_path + ".zip")
    ):
        load_target = (
            pretrained_model_path
            if pretrained_model_path.endswith(".zip")
            else pretrained_model_path + ".zip"
        )
        print(f"🔄 Continuing training from: {load_target}")
        model = PPO.load(
            load_target,
            env=env,
            device=device,
            tensorboard_log=tb_log,
            learning_rate=config.LEARNING_RATE,
            ent_coef=ent_coef,
        )
    else:
        model = PPO(
            "MlpPolicy",
            env,
            device=device,
            verbose=1,
            tensorboard_log=tb_log,
            learning_rate=config.LEARNING_RATE,
            n_steps=config.N_STEPS,
            batch_size=config.BATCH_SIZE,
            n_epochs=config.N_EPOCHS,
            gamma=config.GAMMA,
            gae_lambda=config.GAE_LAMBDA,
            ent_coef=ent_coef,
            policy_kwargs={"net_arch": {"pi": config.NET_ARCH, "vf": config.NET_ARCH}},
            seed=42,
        )

    observation_size = model.observation_space.shape
    if observation_size is None:
        return
    obs_dim = observation_size[0]
    print(f"Starting Self-Play Training ({obs_dim}-in, 2-out)...")

    callback = SelfPlayCallback(checkpoint_dir=checkpoint_dir, verbose=1)
    model.learn(total_timesteps=total_timesteps, callback=callback, progress_bar=True)

    # 1. SB3標準形式での保存
    model_path = os.path.join(save_dir, "klask_ppo_model")
    model.save(model_path)
    print(f"SB3 Model saved to {model_path}.zip")

    # 2. ONNX形式での出力 (公式ドキュメント準拠)
    policy = model.policy
    onnxable_model = OnnxablePolicy(policy.mlp_extractor, policy.action_net)
    onnxable_model.eval()

    dummy_input = th.randn(1, *list(observation_size)).to(device)
    onnx_path = os.path.join(save_dir, "klask_ppo_model.onnx")

    th.onnx.export(
        onnxable_model,
        (dummy_input,),
        onnx_path,
        opset_version=18,
        input_names=["observation"],
        output_names=["action"],
        dynamic_axes={
            "observation": {0: "batch_size"},
            "action": {0: "batch_size"},
        },
    )
    print(f"ONNX Model exported to {onnx_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train Klask RL Agent with Self-Play")
    parser.add_argument("--run-name", type=str, default="default", help="Identifier for this training run")
    parser.add_argument("--timesteps", type=int, default=config.TOTAL_TIMESTEPS, help="Total timesteps to train")
    parser.add_argument("--ent-coef", type=float, default=config.ENT_COEF, help="Entropy coefficient for PPO")
    parser.add_argument("--envs", type=int, default=config.NUM_ENVS, help="Number of parallel environments")
    parser.add_argument("--pretrained-model", type=str, default=None, help="Path to pretrained model .zip to continue training")
    args = parser.parse_args()

    train(
        run_name=args.run_name,
        total_timesteps=args.timesteps,
        ent_coef=args.ent_coef,
        num_envs=args.envs,
        pretrained_model_path=args.pretrained_model,
    )

