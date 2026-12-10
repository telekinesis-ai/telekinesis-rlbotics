"""Loading a trained policy for inference, and finding one in a registry, without torch.

A trained policy is one ``.onnx`` file. Alongside its weights it can carry a
:class:`~telekinesis.rlbotics.config.PolicyManifest`, stored in the file's own metadata: what it
observes, and how fast it expects to be called. A :class:`PolicyRegistry` is a folder of such files, so a script can list, describe and
load a policy by name instead of by path.

Attributes:
    MANIFEST_KEY: The ONNX metadata key the manifest is stored under.
    POLICY_FILENAME: Name every policy is stored under inside the registry.
    POLICY_DIR_ENV: Environment variable naming the default registry folder.
    DEFAULT_POLICY_DIR: Registry folder used when neither a path nor the variable is given.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
from loguru import logger

from telekinesis.rlbotics.config import (
    POLICY_NAME,
    POLICY_VERSION,
    PolicyInfo,
    PolicyManifest,
)

MANIFEST_KEY = "telekinesis.manifest"
POLICY_FILENAME = "policy.onnx"
POLICY_DIR_ENV = "RLBOTICS_POLICY_DIR"
DEFAULT_POLICY_DIR = "policies"


class Policy:
    """A trained policy loaded from ONNX, for acting in an environment.

    This is the deployment side of training: it needs neither torch nor any part of the training
    stack, only :mod:`onnxruntime` and numpy. Everything the policy needs is inside the exported
    graph, including the observation normalization it was trained with and the scaling onto the
    environment's action range, so raw observations go in and environment-ready actions come out.

    A policy exported with a manifest also knows what it is: :attr:`manifest` says what it observes
    and how it was evaluated.

    Example:
        Load an exported policy and act with it::

            policy = Policy("logs/experiment/2026-01-31_10-15-00/policy.onnx")
            action = policy.get_action(observation)
    """

    def __init__(self, path: str | Path) -> None:
        """Load an exported policy.

        Args:
            path: Path to a ``.onnx`` file written by
                :meth:`~telekinesis.rlbotics.runner.OnPolicyRunner.export`.

        Raises:
            FileNotFoundError: If there is no file at ``path``.
            ImportError: If onnxruntime is not installed.
            ValueError: If the file carries a manifest that is not valid.
        """
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"No exported policy at '{path}'.")

        try:
            import onnxruntime
        except ImportError as error:  # pragma: no cover - depends on the environment
            raise ImportError(
                "Running an exported policy needs onnxruntime. Install it with: pip install "
                "onnxruntime"
            ) from error

        self.path = path
        self.session = onnxruntime.InferenceSession(str(path))
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        raw = self.session.get_modelmeta().custom_metadata_map.get(MANIFEST_KEY)
        self.manifest: PolicyManifest | None = (
            PolicyManifest.from_json(raw, source=path) if raw else None
        )
        """What the policy says about itself, or None if it was exported without a manifest."""

    @staticmethod
    def _import_onnx():
        """Import onnx, which writing or reading a manifest outside a running policy needs.

        Returns:
            The onnx module.

        Raises:
            ImportError: If onnx is not installed.
        """
        try:
            import onnx
        except ImportError as error:  # pragma: no cover - depends on the environment
            raise ImportError(
                "Reading or writing a policy manifest needs onnx. Install it with: pip install onnx"
            ) from error
        return onnx

    @classmethod
    def embed_manifest(cls, path: str | Path, manifest: PolicyManifest) -> None:
        """Store a manifest in a policy file's metadata, replacing any already there.

        The file is rewritten through a temporary file, so an interruption leaves the original intact.

        Args:
            path: The ``.onnx`` file to write into.
            manifest: The manifest to store.

        Raises:
            FileNotFoundError: If there is no file at ``path``.
            ImportError: If onnx is not installed.
        """
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"No exported policy at '{path}'.")

        onnx = cls._import_onnx()
        model = onnx.load(str(path))

        others = [entry for entry in model.metadata_props if entry.key != MANIFEST_KEY]
        del model.metadata_props[:]
        model.metadata_props.extend(others)
        entry = model.metadata_props.add()
        entry.key = MANIFEST_KEY
        entry.value = manifest.to_json()

        temporary = path.with_name(f".{path.name}.tmp")
        onnx.save(model, str(temporary))
        temporary.replace(path)

    @classmethod
    def read_manifest(cls, path: str | Path) -> PolicyManifest | None:
        """Read the manifest stored in a policy file, without running the policy.

        Args:
            path: The ``.onnx`` file to read.

        Returns:
            The manifest, or None if the file carries none, as a policy exported without one does not.

        Raises:
            FileNotFoundError: If there is no file at ``path``.
            ValueError: If the file is not an ONNX model, or carries a manifest that is not valid.
            ImportError: If onnx is not installed.
        """
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"No exported policy at '{path}'.")

        onnx = cls._import_onnx()
        # Imported here: running a policy needs onnxruntime alone, and only reading a file needs this
        from google.protobuf.message import DecodeError

        try:
            model = onnx.load(str(path), load_external_data=False)
        except DecodeError as error:
            raise ValueError(f"'{path}' is not an ONNX model: {error}") from error

        for entry in model.metadata_props:
            if entry.key == MANIFEST_KEY:
                return PolicyManifest.from_json(entry.value, source=path)
        return None

    @property
    def obs_dim(self) -> int:
        """Number of observation values the policy expects."""
        return int(self.session.get_inputs()[0].shape[-1])

    @property
    def num_actions(self) -> int:
        """Number of action values the policy produces."""
        return int(self.session.get_outputs()[0].shape[-1])

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        """Compute the action for an observation.

        The action is deterministic: the exported graph carries the mean of the trained policy,
        not a sample from it, which is what deployment wants.

        Args:
            obs: A single observation of shape ``(obs_dim,)`` or a batch of shape
                ``(batch, obs_dim)``.

        Returns:
            The action, shaped ``(num_actions,)`` for a single observation or
            ``(batch, num_actions)`` for a batch, already scaled to the environment's action range.
        """
        single = obs.ndim == 1
        batch = np.asarray(obs, dtype=np.float32)
        if single:
            batch = batch[None]

        action = self.session.run([self.output_name], {self.input_name: batch})[0]
        return action[0] if single else action

    def __repr__(self) -> str:
        """Return a short description of the loaded policy."""
        label = (
            f"{self.manifest.name}@{self.manifest.version}"
            if self.manifest is not None
            else self.path.name
        )
        return f"Policy('{label}', obs_dim={self.obs_dim}, num_actions={self.num_actions})"


class PolicyRegistry:
    """A folder of published policies, found by name.

    Each policy lives at ``<path>/<name>/<version>/policy.onnx``. The manifest inside the file is the
    source of truth for what a policy is, so the folder holds nothing else: no index to fall out of
    step, and a policy copied out of the registry is still itself.

    Publishing is how a policy gets in. The registry never overwrites: a published version stays as
    it was, so a bad publish cannot destroy a good policy. Nothing here needs torch or a simulator.

    Example:
        Publish a trained policy, then load it by name::

            registry = PolicyRegistry("policies")
            registry.publish("logs/exp/run/policy.onnx")
            policy = registry.load("g1_walk_payload")
    """

    def __init__(self, path: str | Path | None = None) -> None:
        """Open a registry.

        Args:
            path: The registry folder. Defaults to None, which uses ``$RLBOTICS_POLICY_DIR`` and then
                ``policies``. It need not exist yet: publishing creates it.
        """
        if path is None:
            path = os.environ.get(POLICY_DIR_ENV, DEFAULT_POLICY_DIR)
        self.path = Path(path).expanduser()

    def publish(self, path: str | Path) -> PolicyInfo:
        """Add an exported policy to the registry, under the name and version its manifest gives.

        Args:
            path: The ``.onnx`` file to publish.

        Returns:
            The listing entry of the published policy.

        Raises:
            FileNotFoundError: If there is no file at ``path``.
            ValueError: If the file has no manifest, or that name and version are already published.
        """
        path = Path(path)
        manifest = Policy.read_manifest(path)
        if manifest is None:
            raise ValueError(
                f"'{path}' carries no manifest, so the registry cannot tell what it is. Export it "
                "with a manifest."
            )

        directory = self.path / manifest.name / manifest.version
        destination = directory / POLICY_FILENAME
        if destination.exists():
            raise ValueError(
                f"'{manifest.name}@{manifest.version}' is already published. A published version is "
                "never replaced: give the new policy a new version."
            )

        # Copied under a temporary name and renamed, so a reader never finds half a file
        directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / f".{POLICY_FILENAME}.tmp"
        shutil.copyfile(path, temporary)
        temporary.replace(destination)

        return PolicyInfo.from_manifest(manifest, destination)

    def list(self) -> list[PolicyInfo]:
        """List the published policies, ordered by name and then version.

        A file that cannot be read is skipped with a warning, so one bad file does not hide the rest.

        Returns:
            One entry per published version.
        """
        found = []
        for name in self._names():
            for version in self._versions(name):
                file = self.path / name / version / POLICY_FILENAME
                try:
                    manifest = Policy.read_manifest(file)
                except (OSError, ValueError) as error:
                    logger.warning(f"   Skipping '{file}': {error}")
                    continue
                if manifest is None:
                    logger.warning(f"   Skipping '{file}': it carries no manifest.")
                    continue
                found.append(PolicyInfo.from_manifest(manifest, file))
        return found

    def describe(self, reference: str) -> PolicyManifest:
        """Return the manifest of a policy, without loading its weights into a session.

        Args:
            reference: A policy name, which means its latest version, or ``name@version``.

        Returns:
            The manifest.

        Raises:
            KeyError: If no such policy is published.
            ValueError: If the file carries no valid manifest.
        """
        file = self._resolve(reference)
        manifest = Policy.read_manifest(file)
        if manifest is None:
            raise ValueError(f"'{file}' carries no manifest.")
        return manifest

    def load(self, reference: str) -> Policy:
        """Load a policy, ready to act.

        Args:
            reference: A policy name, which means its latest version, or ``name@version``. A script
                that must keep behaving the same should pin the version.

        Returns:
            The policy.

        Raises:
            KeyError: If no such policy is published.
        """
        return Policy(self._resolve(reference))

    @staticmethod
    def _version_key(version: str) -> tuple[int, ...]:
        """Return a sort key that orders versions numerically, so 1.10.0 follows 1.9.0."""
        return tuple(int(part) for part in version.split("."))

    def _names(self) -> list[str]:
        """Return the names of the policies in the registry, sorted."""
        if not self.path.is_dir():
            return []
        return sorted(
            entry.name
            for entry in self.path.iterdir()
            if entry.is_dir() and POLICY_NAME.match(entry.name)
        )

    def _versions(self, name: str) -> list[str]:
        """Return the published versions of a policy, oldest first.

        Args:
            name: Policy name.

        Returns:
            The versions, ordered numerically.
        """
        directory = self.path / name
        if not directory.is_dir():
            return []
        versions = [
            entry.name
            for entry in directory.iterdir()
            if POLICY_VERSION.match(entry.name) and (entry / POLICY_FILENAME).is_file()
        ]
        return sorted(versions, key=self._version_key)

    def _resolve(self, reference: str) -> Path:
        """Return the file a reference names.

        Args:
            reference: A policy name, or ``name@version``.

        Returns:
            The path of the policy file.

        Raises:
            KeyError: If no such policy, or no such version of it, is published.
        """
        name, _, version = reference.partition("@")

        versions = self._versions(name)
        if not versions:
            raise KeyError(f"No policy named '{name}' in '{self.path}'. Published: {self._names()}.")

        if not version:
            version = versions[-1]
        elif version not in versions:
            raise KeyError(f"'{name}' has no version '{version}'. Published: {versions}.")

        return self.path / name / version / POLICY_FILENAME
