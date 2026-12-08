#!/usr/bin/env python3
"""
Incremental render-id table ("table 2") and its lookup into the custom instance map ("table 1").

Isaac Sim's instance segmentation gives each pixel a render id, plus a per-frame ``idToLabels`` dict (render id ->
prim path) covering the instances visible in that frame. Render ids are unique across the stage and stable within one
launch, so a single table can be grown as new ids appear, instead of being rebuilt every frame:

    pixel render id --(this table)--> prim path --(table 1: prim_path_to_custom_id)--> custom id (bin_counts row)

Depends only on torch and the standard library.
"""
import re

import torch

SKIP_LABELS = {"BACKGROUND", "UNLABELLED"}
_ENV_RE = re.compile(r"/envs/env_(\d+)/")


class RenderIdConflictError(RuntimeError):
    """A render id was seen pointing at two different prims (render ids are assumed stable within a launch)."""


class RenderIdTable:
    """
    :param prim_path_to_custom_id: table 1 per env, ``{"env_<i>": {prim_path: custom_id}}``.
    :param validate_every: every N-th ``update`` re-checks all ids in the frame against the table (new ids are always
        checked); 0 disables the periodic check.
    """

    def __init__(self, prim_path_to_custom_id: dict[str, dict], device="cpu", validate_every: int = 100):
        self.prim_path_to_custom_id = prim_path_to_custom_id
        self.device = device
        self.validate_every = validate_every
        self.labels: dict[int, str] = {}  # render id -> prim path (table 2, including BACKGROUND / UNLABELLED)
        self._seen_keys: set = set()  # raw idToLabels keys already processed (str or int, as Replicator gives them)
        self._lut_custom = torch.full((1,), -1, dtype=torch.int64, device=device)  # render id -> custom id
        self._lut_env = torch.full((1,), -1, dtype=torch.int64, device=device)  # render id -> env index
        self._env_luts: dict[int, torch.Tensor] = {}  # cached per-env views, invalidated when the table grows
        self.version = 0  # bumped whenever new ids are added
        self._n_updates = 0
        # dicts already fully processed: id(dict) -> (dict, size). The Newton renderer hands out the same idToLabels
        # dict (every instance in the scene, ~40k) every frame and for every sensor; these are skipped in O(1)
        # instead of diffing every key. Holding the dict keeps its id from being reused; bounded, since Isaac RTX
        # builds a new (small) dict each frame.
        self._processed: dict[int, tuple[dict, int]] = {}
        self._max_processed = 16
        return

    # ------------------------------------------------------------------------------------------------------------------

    def update(self, id_to_labels: dict) -> int:
        """Add the ids not seen before; returns how many were added. Raises RenderIdConflictError on a changed id."""
        self._n_updates += 1
        processed = self._processed.get(id(id_to_labels))
        if processed is not None and processed[0] is id_to_labels and processed[1] == len(id_to_labels):
            if self.validate_every and self._n_updates % self.validate_every == 0:
                self._validate(id_to_labels, skip=())
            return 0
        new_keys = id_to_labels.keys() - self._seen_keys
        if self.validate_every and self._n_updates % self.validate_every == 0:
            self._validate(id_to_labels, skip=new_keys)
        if not new_keys:
            self._remember_processed(id_to_labels)
            return 0

        render_ids, custom_ids, env_ids = [], [], []
        for key in new_keys:
            render_id, label = int(key), str(id_to_labels[key])
            known = self.labels.get(render_id)
            if known is not None and known != label:
                raise RenderIdConflictError(f"render id {render_id} was {known!r}, now {label!r}")
            self.labels[render_id] = label
            env, custom = self._resolve(label)
            if custom >= 0:
                render_ids.append(render_id)
                custom_ids.append(custom)
                env_ids.append(env)
        self._seen_keys |= new_keys
        self._remember_processed(id_to_labels)

        if render_ids:
            self._grow(max(render_ids) + 1)
            idx = torch.tensor(render_ids, dtype=torch.int64, device=self.device)
            self._lut_custom[idx] = torch.tensor(custom_ids, dtype=torch.int64, device=self.device)
            self._lut_env[idx] = torch.tensor(env_ids, dtype=torch.int64, device=self.device)
            self._env_luts.clear()
            self.version += 1
        return len(render_ids)

    def _remember_processed(self, id_to_labels: dict) -> None:
        if len(self._processed) >= self._max_processed:
            self._processed.pop(next(iter(self._processed)))  # oldest first
        self._processed[id(id_to_labels)] = (id_to_labels, len(id_to_labels))
        return

    def env_lut(self, env_idx: int) -> torch.Tensor:
        """1D tensor: render id -> custom id for ``env_idx``; -1 for other envs, unknown ids, and background."""
        lut = self._env_luts.get(env_idx)
        if lut is None:
            lut = torch.where(self._lut_env == env_idx, self._lut_custom, torch.full_like(self._lut_custom, -1))
            self._env_luts[env_idx] = lut
        return lut

    def lookup(self, render_ids: torch.Tensor, env_idx: torch.Tensor) -> torch.Tensor:
        """
        Custom id of each render id, for pixels from any mix of envs; -1 where the id is unknown, background, or
        belongs to a different env than the pixel's ``env_idx``. Same result as ``env_lut(e)[render_id]`` per pixel.

        :param render_ids: (N,) int64 render ids.
        :param env_idx: (N,) int64 env index of each pixel.
        :return: (N,) int64 custom ids.
        """
        in_range = (render_ids >= 0) & (render_ids < self._lut_custom.numel())
        safe_ids = torch.where(in_range, render_ids, torch.zeros_like(render_ids))
        same_env = self._lut_env[safe_ids] == env_idx
        return torch.where(in_range & same_env, self._lut_custom[safe_ids], torch.full_like(render_ids, -1))

    def env_labels(self, env_idx: int) -> dict[int, str]:
        """Table-2 entries whose prim belongs to ``env_idx`` (for saving with the capture)."""
        return {rid: path for rid, path in self.labels.items() if self._env_of(path) == env_idx}

    # ------------------------------------------------------------------------------------------------------------------

    @staticmethod
    def _env_of(label: str) -> int:
        match = _ENV_RE.search(label)
        return int(match.group(1)) if match else -1

    def _resolve(self, label: str) -> tuple[int, int]:
        """(env index, custom id) of a prim path; custom id -1 for background / unlabelled / unknown prims."""
        if label.upper() in SKIP_LABELS:
            return -1, -1
        env = self._env_of(label)
        custom = self.prim_path_to_custom_id.get(f"env_{env}", {}).get(label) if env >= 0 else None
        return (env, int(custom)) if custom is not None else (-1, -1)

    def _grow(self, size: int) -> None:
        if size <= self._lut_custom.numel():
            return
        new_size = max(size, 2 * self._lut_custom.numel())
        for name in ("_lut_custom", "_lut_env"):
            old = getattr(self, name)
            grown = torch.full((new_size,), -1, dtype=torch.int64, device=self.device)
            grown[: old.numel()] = old
            setattr(self, name, grown)
        return

    def _validate(self, id_to_labels: dict, skip) -> None:
        for key, label in id_to_labels.items():
            if key in skip:
                continue
            known = self.labels.get(int(key))
            if known is not None and known != str(label):
                raise RenderIdConflictError(f"render id {int(key)} was {known!r}, now {str(label)!r}")
        return
