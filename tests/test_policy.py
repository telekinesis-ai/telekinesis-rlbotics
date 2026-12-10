"""Tests for the policy manifest, loading a policy, and the policy registry.

The policies here are tiny ONNX graphs built by hand rather than exported by a runner, so none of
these tests needs torch, which is the point: this is the side of the library a robot computer runs.
"""

import dataclasses

import numpy as np
import pytest

from telekinesis.rlbotics.config import (
    ActionSpec,
    ObservationSpec,
    PolicyInfo,
    PolicyManifest,
)
from telekinesis.rlbotics.policy import (
    MANIFEST_KEY,
    POLICY_DIR_ENV,
    Policy,
    PolicyRegistry,
)

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

OBS_DIM = 4
NUM_ACTIONS = 2


def make_manifest(**overrides) -> PolicyManifest:
    """Build a valid manifest for the tiny policy, with any field overridden."""
    fields = {
        "name": "g1_walk",
        "version": "1.0.0",
        "control_rate_hz": 50.0,
        "observation": ObservationSpec(groups=["actor"], dim=OBS_DIM),
        "action": ActionSpec(dim=NUM_ACTIONS),
    }
    fields.update(overrides)
    return PolicyManifest(**fields)


def make_policy_file(path, manifest: PolicyManifest | None = None, obs_dim: int = OBS_DIM):
    """Write a tiny policy, ``action = observation @ ones``, optionally carrying a manifest."""
    weight = onnx.numpy_helper.from_array(np.ones((obs_dim, NUM_ACTIONS), dtype=np.float32), "w")
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("MatMul", ["observation", "w"], ["action"])],
        "policy",
        [onnx.helper.make_tensor_value_info("observation", onnx.TensorProto.FLOAT, ["batch", obs_dim])],
        [onnx.helper.make_tensor_value_info("action", onnx.TensorProto.FLOAT, ["batch", NUM_ACTIONS])],
        [weight],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))
    if manifest is not None:
        Policy.embed_manifest(path, manifest)
    return path


class TestManifest:
    """Test that a manifest is validated, and survives a round trip through plain dictionaries."""

    def test_round_trips_through_a_dictionary(self):
        """Test that a manifest rebuilds from its own dictionary, nested specs included."""
        manifest = make_manifest()

        rebuilt = PolicyManifest.from_dict(manifest.to_dict())

        assert rebuilt == manifest
        assert isinstance(rebuilt.observation, ObservationSpec)
        assert isinstance(rebuilt.action, ActionSpec)

    @pytest.mark.parametrize("name", ["G1Walk", "1walk", "g1-walk", "", "g1 walk"])
    def test_rejects_a_malformed_name(self, name):
        """Test that a name must be lowercase letters, digits and underscores starting with a letter."""
        with pytest.raises(ValueError, match="'name'"):
            make_manifest(name=name)

    @pytest.mark.parametrize("version", ["1", "1.0", "v1.0.0", "1.0.0-rc1", ""])
    def test_rejects_a_malformed_version(self, version):
        """Test that a version must look like 1.0.0."""
        with pytest.raises(ValueError, match="'version'"):
            make_manifest(version=version)

    def test_rejects_a_non_positive_control_rate(self):
        """Test that the control rate must be positive."""
        with pytest.raises(ValueError, match="control_rate_hz"):
            make_manifest(control_rate_hz=0)

    def test_rejects_an_unknown_key(self):
        """Test that a misspelled field fails loudly instead of being dropped."""
        data = make_manifest().to_dict()
        data["embodyment"] = "UnitreeG1"

        with pytest.raises(ValueError, match="Unknown key"):
            PolicyManifest.from_dict(data)


class TestEmbeddedManifest:
    """Test storing a manifest in a policy file, and reading it back."""

    def test_reads_back_what_was_written(self, tmp_path):
        """Test that the manifest in a file is the one that was put there."""
        manifest = make_manifest()
        path = make_policy_file(tmp_path / "policy.onnx", manifest)

        assert Policy.read_manifest(path) == manifest

    def test_a_file_without_a_manifest_reads_as_none(self, tmp_path):
        """Test that a policy exported without a manifest is not an error."""
        path = make_policy_file(tmp_path / "policy.onnx")

        assert Policy.read_manifest(path) is None

    def test_writing_again_replaces_the_manifest(self, tmp_path):
        """Test that there is only ever one manifest in a file."""
        path = make_policy_file(tmp_path / "policy.onnx", make_manifest(version="1.0.0"))

        Policy.embed_manifest(path, make_manifest(version="2.0.0"))

        assert Policy.read_manifest(path).version == "2.0.0"
        keys = [entry.key for entry in onnx.load(str(path)).metadata_props]
        assert keys.count(MANIFEST_KEY) == 1

    def test_writing_leaves_no_temporary_file(self, tmp_path):
        """Test that the file is rewritten in place, not left beside a leftover."""
        make_policy_file(tmp_path / "policy.onnx", make_manifest())

        assert [entry.name for entry in tmp_path.iterdir()] == ["policy.onnx"]

    def test_writing_keeps_the_policy_working(self, tmp_path):
        """Test that embedding a manifest does not change what the policy computes."""
        path = make_policy_file(tmp_path / "policy.onnx", make_manifest())

        action = Policy(path).get_action(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))

        np.testing.assert_allclose(action, [10.0, 10.0])

    def test_a_missing_file_is_reported(self, tmp_path):
        """Test that reading or writing a file that is not there says so."""
        with pytest.raises(FileNotFoundError):
            Policy.read_manifest(tmp_path / "missing.onnx")
        with pytest.raises(FileNotFoundError):
            Policy.embed_manifest(tmp_path / "missing.onnx", make_manifest())

    def test_a_corrupt_manifest_is_reported_with_its_file(self, tmp_path):
        """Test that a manifest that does not parse is an error, not a silent None."""
        path = make_policy_file(tmp_path / "policy.onnx")
        model = onnx.load(str(path))
        entry = model.metadata_props.add()
        entry.key, entry.value = MANIFEST_KEY, "{not json"
        onnx.save(model, str(path))

        with pytest.raises(ValueError, match="not valid"):
            Policy.read_manifest(path)
        with pytest.raises(ValueError, match="not valid"):
            Policy(path)


class TestPolicy:
    """Test what a loaded policy knows about itself."""

    def test_carries_its_manifest(self, tmp_path):
        """Test that a policy exported with a manifest exposes it."""
        manifest = make_manifest()
        policy = Policy(make_policy_file(tmp_path / "policy.onnx", manifest))

        assert policy.manifest == manifest

    def test_without_a_manifest_it_is_none(self, tmp_path):
        """Test that a bare policy still loads, as it did before manifests existed."""
        policy = Policy(make_policy_file(tmp_path / "policy.onnx"))

        assert policy.manifest is None
        assert policy.obs_dim == OBS_DIM

    def test_repr_names_the_policy_and_its_version(self, tmp_path):
        """Test that the description says which policy this is."""
        policy = Policy(make_policy_file(tmp_path / "policy.onnx", make_manifest()))

        assert "g1_walk@1.0.0" in repr(policy)


class TestRegistryPublish:
    """Test getting a policy into the registry."""

    def _publish(self, tmp_path, registry, **kwargs):
        """Write a policy with the given manifest overrides and publish it."""
        manifest_names = {field.name for field in dataclasses.fields(PolicyManifest)}
        manifest_fields = {key: kwargs.pop(key) for key in list(kwargs) if key in manifest_names}
        path = make_policy_file(tmp_path / "source.onnx", make_manifest(**manifest_fields))
        return registry.publish(path, **kwargs)

    def test_stores_the_policy_under_its_name_and_version(self, tmp_path):
        """Test the layout: one folder per name, one per version."""
        registry = PolicyRegistry(tmp_path / "registry")

        info = self._publish(tmp_path, registry)

        assert info.path == tmp_path / "registry" / "g1_walk" / "1.0.0" / "policy.onnx"
        assert info.path.is_file()
        assert isinstance(info, PolicyInfo)
        assert (info.name, info.version) == ("g1_walk", "1.0.0")

    def test_creates_the_registry_folder(self, tmp_path):
        """Test that a registry need not exist before the first publish."""
        registry = PolicyRegistry(tmp_path / "does" / "not" / "exist")

        self._publish(tmp_path, registry)

        assert registry.path.is_dir()

    def test_leaves_no_temporary_file(self, tmp_path):
        """Test that the registry holds only published policies."""
        registry = PolicyRegistry(tmp_path / "registry")

        info = self._publish(tmp_path, registry)

        assert [entry.name for entry in info.path.parent.iterdir()] == ["policy.onnx"]

    def test_refuses_a_policy_without_a_manifest(self, tmp_path):
        """Test that the registry will not guess what an unlabelled file is."""
        registry = PolicyRegistry(tmp_path / "registry")
        path = make_policy_file(tmp_path / "bare.onnx")

        with pytest.raises(ValueError, match="carries no manifest"):
            registry.publish(path)

        assert registry.list() == []

    def test_refuses_a_missing_file(self, tmp_path):
        """Test that publishing a path that does not exist says so."""
        with pytest.raises(FileNotFoundError):
            PolicyRegistry(tmp_path / "registry").publish(tmp_path / "missing.onnx")

    def test_never_replaces_a_published_version(self, tmp_path):
        """Test that publishing the same name and version again is refused, and changes nothing."""
        registry = PolicyRegistry(tmp_path / "registry")
        first = self._publish(tmp_path, registry)
        before = first.path.read_bytes()

        with pytest.raises(ValueError, match="already published"):
            self._publish(tmp_path, registry, control_rate_hz=10.0)

        assert first.path.read_bytes() == before


class TestRegistryRead:
    """Test finding, describing and loading what has been published."""

    @pytest.fixture
    def registry(self, tmp_path):
        """A registry holding three versions of one policy and a second policy."""
        registry = PolicyRegistry(tmp_path / "registry")
        for index, version in enumerate(["1.9.0", "1.10.0", "1.2.0"]):
            path = make_policy_file(
                tmp_path / f"source_{index}.onnx", make_manifest(version=version)
            )
            registry.publish(path)
        other = make_manifest(name="h2_walk")
        registry.publish(make_policy_file(tmp_path / "other.onnx", other))
        return registry

    def test_lists_by_name_then_numeric_version(self, registry):
        """Test that 1.10.0 follows 1.9.0, which sorting the text would get wrong."""
        listed = [(info.name, info.version) for info in registry.list()]

        assert listed == [
            ("g1_walk", "1.2.0"),
            ("g1_walk", "1.9.0"),
            ("g1_walk", "1.10.0"),
            ("h2_walk", "1.0.0"),
        ]

    def test_an_empty_or_missing_registry_lists_nothing(self, tmp_path):
        """Test that looking in a registry that does not exist yet is not an error."""
        assert PolicyRegistry(tmp_path / "nothing").list() == []

    def test_describes_the_latest_version_by_default(self, registry):
        """Test that a bare name means the newest version, in version order."""
        assert registry.describe("g1_walk").version == "1.10.0"

    def test_describes_a_pinned_version(self, registry):
        """Test that name@version names exactly that version."""
        manifest = registry.describe("g1_walk@1.2.0")

        assert manifest.version == "1.2.0"

    def test_describing_reads_the_manifest_without_a_session(self, registry):
        """Test that describe returns the manifest itself."""
        assert isinstance(registry.describe("g1_walk"), PolicyManifest)

    def test_loads_a_policy_that_runs(self, registry):
        """Test that a loaded policy is the same Policy a training script runs."""
        policy = registry.load("g1_walk@1.9.0")

        assert isinstance(policy, Policy)
        assert policy.manifest.version == "1.9.0"
        np.testing.assert_allclose(policy.get_action(np.ones(OBS_DIM, dtype=np.float32)), [4.0, 4.0])

    def test_an_unknown_policy_lists_what_exists(self, registry):
        """Test that a typo in a name says what could have been meant."""
        with pytest.raises(KeyError, match=r"No policy named 'g1_run'.*g1_walk"):
            registry.load("g1_run")

    def test_an_unknown_version_lists_what_exists(self, registry):
        """Test that asking for a version that was never published says which were."""
        with pytest.raises(KeyError, match=r"no version '9.9.9'.*1.10.0"):
            registry.describe("g1_walk@9.9.9")

    def test_skips_a_file_it_cannot_read(self, registry):
        """Test that one corrupt file does not hide the rest of the registry."""
        broken = registry.path / "broken_one" / "1.0.0"
        broken.mkdir(parents=True)
        (broken / "policy.onnx").write_bytes(b"not an onnx file")

        names = {info.name for info in registry.list()}

        assert names == {"g1_walk", "h2_walk"}

    def test_ignores_folders_that_are_not_policies(self, registry):
        """Test that stray files and folders in the registry are not mistaken for policies."""
        (registry.path / "notes.txt").write_text("hello")
        (registry.path / "Not A Name").mkdir()
        (registry.path / "g1_walk" / "draft").mkdir()

        assert len(registry.list()) == 4


class TestRegistryLocation:
    """Test where a registry looks when it is not told."""

    def test_an_explicit_path_wins(self, tmp_path, monkeypatch):
        """Test that a path given directly beats the environment."""
        monkeypatch.setenv(POLICY_DIR_ENV, str(tmp_path / "from_env"))

        assert PolicyRegistry(tmp_path / "given").path == tmp_path / "given"

    def test_falls_back_to_the_environment(self, tmp_path, monkeypatch):
        """Test that the environment names the registry when no path is given."""
        monkeypatch.setenv(POLICY_DIR_ENV, str(tmp_path / "from_env"))

        assert PolicyRegistry().path == tmp_path / "from_env"

    def test_falls_back_to_a_policies_folder(self, monkeypatch):
        """Test the default when neither a path nor the environment says."""
        monkeypatch.delenv(POLICY_DIR_ENV, raising=False)

        assert str(PolicyRegistry().path) == "policies"


class TestManifestJson:
    """Test the text a manifest is stored as."""

    def test_round_trips_through_json(self):
        """Test that the stored text rebuilds the same manifest."""
        manifest = make_manifest()

        assert PolicyManifest.from_json(manifest.to_json()) == manifest

    def test_rejects_text_that_is_not_json(self):
        """Test that a broken manifest is an error naming where it came from."""
        with pytest.raises(ValueError, match=r"manifest in 'policy.onnx' is not valid"):
            PolicyManifest.from_json("{not json", source="policy.onnx")

    def test_rejects_json_that_is_not_a_manifest(self):
        """Test that well-formed JSON is still checked as a manifest."""
        with pytest.raises(ValueError, match="not valid"):
            PolicyManifest.from_json('{"name": "g1_walk"}')
