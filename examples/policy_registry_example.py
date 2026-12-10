"""Example: publish a trained policy to a registry, then find and load it by name.

A trained ``policy.onnx`` carries its own manifest: what it observes
and how fast it expects to be called. A ``PolicyRegistry`` is a folder of such files, so a script (or an agent) can list, describe and load a policy by name without ever
knowing a path.

Running a loaded policy is covered by ``training_example.py``.

    python examples/policy_registry_example.py logs/mjlab_ppo/2026-08-06_18-08-47/policy.onnx
"""

import sys

from loguru import logger

from telekinesis.rlbotics.policy import PolicyRegistry


def main() -> int:
    """Publish the policy given on the command line, then read it back."""
    policy_path = sys.argv[1]

    # 1. Open the registry: a folder, $RLBOTICS_POLICY_DIR by default
    registry = PolicyRegistry("policies")

    # 2. Publish a trained policy, under the name and version inside it
    registry.publish(policy_path)

    # 3. List what is in the registry
    for info in registry.list():
        logger.info(f"{info.name}@{info.version}")

    # 4. Describe one policy. This reads the manifest only, no weights
    manifest = registry.describe("g1_walk_payload")
    logger.info(f"observes {manifest.observation.groups}, acts on {manifest.action.dim} values")
    logger.info(f"called at {manifest.control_rate_hz} Hz")

    # 5. Load it: the latest version, or pin one with "g1_walk_payload@1.0.0"
    policy = registry.load("g1_walk_payload")

    # 6. Use it: observation in, action out, as in training_example.py
    # action = policy.get_action(observation=...)

    return 0


if __name__ == "__main__":
    sys.exit(main())
