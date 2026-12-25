import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer

from ppo.networks import Actor, ObsNormalizer
from tasks.velocity.env_cfg import make_env_cfg


@dataclass
class PlayCfg:
    checkpoint: str | None = None  # None -> ultimo model_*.pt dell'ultimo run in log_dir
    log_dir: str = "logs"
    num_envs: int = 1
    # native: finestra MuJoCo (su macOS va lanciato con `mjpython`, vedi `pixi run play-native`)
    # viser: viewer nel browser, funziona ovunque
    viewer: Literal["auto", "native", "viser"] = "auto"


def latest_checkpoint(log_dir):
    runs = sorted(p for p in Path(log_dir).iterdir() if p.is_dir() and any(p.glob("model_*.pt")))
    if not runs:
        raise FileNotFoundError(f"nessun checkpoint in {log_dir}/")
    return max(runs[-1].glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))


def native_viewer_available():
    if sys.platform == "darwin":
        # su macOS il viewer nativo funziona solo sotto `mjpython`, che imposta questa variabile
        import mujoco.viewer
        return getattr(mujoco.viewer, "_MJPYTHON", None) is not None
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


class Policy:
    """Policy deterministica: normalizza le obs e restituisce la media della gaussiana."""

    def __init__(self, ckpt, device):
        self.normalizer = ObsNormalizer(ckpt["obs_dim"]).to(device)
        self.normalizer.load_state_dict(ckpt["normalizer"])
        self.act = Actor(ckpt["obs_dim"], ckpt["act_dim"]).to(device)
        self.act.load_state_dict(ckpt["actor"])
        self.act.eval()

    @torch.no_grad()
    def __call__(self, obs):
        # niente sampling in valutazione: si usa la media, non si esplora
        return self.act(self.normalizer(obs["actor"]))


def main(cfg: PlayCfg):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    path = Path(cfg.checkpoint) if cfg.checkpoint else latest_checkpoint(cfg.log_dir)
    ckpt = torch.load(path, map_location=device)
    print(f"loaded {path} (iteration {ckpt['iteration']})")

    env = ManagerBasedRlEnv(make_env_cfg(num_envs=cfg.num_envs), device=device)
    env.reset()
    policy = Policy(ckpt, device)

    viewer = cfg.viewer
    if viewer == "auto":
        viewer = "native" if native_viewer_available() else "viser"
    elif viewer == "native" and not native_viewer_available():
        raise SystemExit("viewer nativo non disponibile: su macOS lancia con `mjpython play.py` (o `pixi run play-native`)")
    print(f"viewer: {viewer}" + (" -> apri http://localhost:8080" if viewer == "viser" else ""))

    try:
        if viewer == "native":
            NativeMujocoViewer(env, policy).run()
        else:
            ViserPlayViewer(env, policy).run()
    finally:
        env.close()


if __name__ == "__main__":
    main(tyro.cli(PlayCfg))
