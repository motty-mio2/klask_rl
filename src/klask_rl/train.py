import argparse
import os
from typing import Any

import numpy as np
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from klask_rl import config
from klask_rl.env import KlaskEnv
from klask_rl.utils import get_device


class SelfPlayCallback(BaseCallback):
    """学習中のモデルを環境の練習相手としてセットするコールバック (ETH self_play 再現)"""

    def __init__(self, checkpoint_dir: str = "models/checkpoints", verbose: int = 0) -> None:
        super().__init__(verbose)
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.saved_checkpoints: list[str] = []
        self.latest_path = os.path.join(self.checkpoint_dir, "klask_ppo_latest")
        self.next_checkpoint = config.SAVE_CHECKPOINT_STEPS
        self.next_opponent_update = config.OPPONENT_UPDATE_STEPS
        self.rng = np.random.default_rng(0)
        self.outcomes = ["win_goal", "win_klask", "lose_goal", "lose_klask", "timeout"]

    def _on_training_start(self) -> None:
        n = self.training_env.num_envs
        for i in range(n):
            self.training_env.env_method("set_opponent_policy", "heuristic", indices=[i])

    def _sample_opponent(self) -> str:
        r = self.rng.random()
        if r < config.OPPONENT_PROB_HEURISTIC:
            return "heuristic"
        if r < config.OPPONENT_PROB_HEURISTIC + config.OPPONENT_PROB_PAST and self.saved_checkpoints:
            w = np.arange(1, len(self.saved_checkpoints) + 1, dtype=np.float64)
            return str(self.rng.choice(self.saved_checkpoints, p=w / w.sum()))
        return self.latest_path

    def _on_step(self) -> bool:
        # 勝敗内訳のロギング
        for info in self.locals.get("infos", []):
            if "outcome" in info and info["outcome"] is not None:
                for o in self.outcomes:
                    self.logger.record_mean(f"selfplay/{o}", float(info["outcome"] == o))
            if "num_hits" in info:
                self.logger.record_mean("selfplay/hits_per_episode", float(info["num_hits"]))

        # 定期的なチェックポイント保存
        if self.num_timesteps >= self.next_checkpoint:
            self.next_checkpoint += config.SAVE_CHECKPOINT_STEPS
            checkpoint_path = os.path.join(self.checkpoint_dir, f"klask_ppo_{self.num_timesteps}_steps")
            self.model.save(checkpoint_path)
            self.saved_checkpoints.append(checkpoint_path)
            if self.verbose > 0:
                print(f"\n[SelfPlayCallback] Saved checkpoint to {checkpoint_path}")

        # 定期的な練習相手更新
        if self.num_timesteps >= self.next_opponent_update:
            self.next_opponent_update += config.OPPONENT_UPDATE_STEPS
            self.model.save(self.latest_path)
            choices = [self._sample_opponent() for _ in range(self.training_env.num_envs)]
            for i, opp in enumerate(choices):
                self.training_env.env_method("set_opponent_policy", opp, indices=[i])
            if self.verbose > 0:
                names = [os.path.basename(c) for c in choices]
                print(f"\n[SelfPlayCallback] Opponents updated: {names}")
        return True


class OnnxablePolicy(th.nn.Module):
    """ONNXエクスポート用ラッパー"""

    def __init__(self, extractor: th.nn.Module, action_net: th.nn.Module) -> None:
        super().__init__()
        self.extractor = extractor
        self.action_net = action_net

    def forward(self, observation: th.Tensor) -> th.Tensor:
        action_hidden, _ = self.extractor(observation)
        return self.action_net(action_hidden)


def export_onnx(model: PPO, output_path: str) -> None:
    """学習済みモデルを単一ファイルの ONNX 形式で出力"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    onnx_policy = OnnxablePolicy(
        model.policy.mlp_extractor,
        model.policy.action_net,
    )
    onnx_policy.eval()
    dummy_input = th.zeros(1, config.OBS_DIM, dtype=th.float32)
    th.onnx.export(
        onnx_policy,
        (dummy_input,),
        output_path,
        opset_version=17,
        dynamo=False,
        input_names=["observation"],
        output_names=["action"],
        dynamic_axes={"observation": {0: "batch_size"}, "action": {0: "batch_size"}},
    )
    data_sidecar = output_path + ".data"
    if os.path.exists(data_sidecar):
        os.remove(data_sidecar)
    print(f"✅ ONNX model exported to: {output_path}")


def train_stage(
    stage_name: str,
    mode: str,
    total_timesteps: int,
    num_envs: int = config.NUM_ENVS,
    pretrained_path: str | None = None,
    use_selfplay_callback: bool = False,
    save_dir: str = "models",
) -> str:
    """単一ステージ (事前学習 or セルフプレイ) のトレーニングを実行"""
    os.makedirs(save_dir, exist_ok=True)
    checkpoint_dir = os.path.join(save_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    def make_env_fn():
        env = KlaskEnv(mode=mode)
        if mode == "pretrain":
            env.set_opponent_policy("heuristic")
        return env

    vec_env = make_vec_env(
        make_env_fn,
        n_envs=num_envs,
        seed=42,
        vec_env_cls=SubprocVecEnv,
    )

    device = get_device()
    tb_log = f"./klask_tensorboard/{stage_name}"

    policy_kwargs = dict(
        activation_fn=th.nn.ELU,
        net_arch=dict(pi=config.NET_ARCH, vf=config.NET_ARCH),
    )

    print("==========================================")
    print(f" Stage: {stage_name} (mode: {mode})")
    print(f" Device: {device} | Envs: {num_envs}")
    print(f" Total Timesteps: {total_timesteps:,}")
    print(f" Gamma: {config.GAMMA} | LR: {config.LEARNING_RATE}")
    print(f" Net Arch: {config.NET_ARCH} (ELU)")
    if pretrained_path:
        print(f" Base Checkpoint: {pretrained_path}")
    print("==========================================")

    if pretrained_path and (os.path.exists(pretrained_path) or os.path.exists(pretrained_path + ".zip")):
        load_target = pretrained_path if pretrained_path.endswith(".zip") else pretrained_path + ".zip"
        print(f"🔄 Loading weights from: {load_target}")
        model = PPO.load(
            load_target,
            env=vec_env,
            device=device,
            tensorboard_log=tb_log,
            learning_rate=config.LEARNING_RATE,
        )
    else:
        model = PPO(
            "MlpPolicy",
            env=vec_env,
            learning_rate=config.LEARNING_RATE,
            n_steps=config.N_STEPS,
            batch_size=config.BATCH_SIZE,
            n_epochs=config.N_EPOCHS,
            gamma=config.GAMMA,
            gae_lambda=config.GAE_LAMBDA,
            clip_range=config.CLIP_RANGE,
            ent_coef=config.ENT_COEF,
            max_grad_norm=config.MAX_GRAD_NORM,
            policy_kwargs=policy_kwargs,
            verbose=1,
            device=device,
            tensorboard_log=tb_log,
        )

    callbacks: list[BaseCallback] = []
    if use_selfplay_callback:
        callbacks.append(SelfPlayCallback(checkpoint_dir=checkpoint_dir, verbose=1))

    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks if callbacks else None,
            reset_num_timesteps=pretrained_path is None,
        )
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user.")

    final_model_path = os.path.join(save_dir, f"klask_ppo_{stage_name}.zip")
    model.save(final_model_path)
    print(f"💾 Model saved to: {final_model_path}")

    # ONNX 出力
    onnx_path = os.path.join(save_dir, f"klask_ppo_{stage_name}.onnx")
    export_onnx(model, onnx_path)

    vec_env.close()
    return final_model_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Klask RL agent (ETH klask_rl reproduction in MuJoCo).")
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["all", "pretrain", "selfplay"],
        help="Training stage: 'pretrain', 'selfplay', or 'all' (pretrain then selfplay)",
    )
    parser.add_argument(
        "--pretrain-steps",
        type=int,
        default=500_000,
        help="Timesteps for pretraining stage",
    )
    parser.add_argument(
        "--selfplay-steps",
        type=int,
        default=2_000_000,
        help="Timesteps for selfplay stage",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=config.NUM_ENVS,
        help="Number of parallel environments",
    )
    parser.add_argument(
        "--load-pretrain",
        type=str,
        default=None,
        help="Pretrained model path to start selfplay directly",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="models",
        help="Directory to save models and logs",
    )
    args = parser.parse_args()

    pretrain_model = args.load_pretrain

    if args.stage in ("all", "pretrain") and pretrain_model is None:
        print("\n🚀 Starting Stage 1: Pre-training (Ball hitting & shooting skills)...")
        pretrain_model = train_stage(
            stage_name="pretrain",
            mode="pretrain",
            total_timesteps=args.pretrain_steps,
            num_envs=args.num_envs,
            pretrained_path=None,
            use_selfplay_callback=False,
            save_dir=args.save_dir,
        )

    if args.stage in ("all", "selfplay"):
        print("\n⚔️ Starting Stage 2: Self-Play (Adversarial Match & Strategy)...")
        train_stage(
            stage_name="selfplay",
            mode="selfplay",
            total_timesteps=args.selfplay_steps,
            num_envs=args.num_envs,
            pretrained_path=pretrain_model,
            use_selfplay_callback=True,
            save_dir=args.save_dir,
        )

    print("\n🎉 Training pipeline completed successfully!")


if __name__ == "__main__":
    main()
