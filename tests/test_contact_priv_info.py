"""Exercise contact observation layouts with tensor fixtures, without Isaac Sim."""

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1]


class BaseEnv:
    def _get_observations(self):
        return {"priv_info": self.priv_info_buf, "obs": self.policy,
                "proprio_hist": self.history}


# Load the actual class without importing IsaacLab or initializing a simulator.
source = ROOT / "hora/tasks/isaaclab/allegro_hand_contact_hora_env.py"
tree = ast.parse(source.read_text())
tree.body = [node for node in tree.body if isinstance(node, ast.ClassDef)]
namespace = {"AllegroHandHoraEnv": BaseEnv, "torch": torch}
exec(compile(tree, str(source), "exec"), namespace)
ContactEnv = namespace["AllegroHandContactHoraEnv"]


def make_env(dimension, variant=None, threshold=0.05):
    env = ContactEnv.__new__(ContactEnv)
    env.min_contact_force = threshold
    env._setup_contact_priv_info({
        "privInfo": {} if variant is None else {"contactVariant": variant},
        "hora": {"privInfoDim": dimension},
    })
    env.priv_info_buf = torch.zeros((2, dimension), dtype=torch.float64)
    env.priv_info_buf[:, :9] = torch.arange(18).reshape(2, 9)
    env.policy = torch.zeros(2, 96)
    env.history = torch.zeros(2, 30, 32)
    # Nontrivial body IDs catch accidental dependence on articulation body order.
    env.fingertip_body_ids = [3, 1, 4, 0]
    root = torch.tensor([[1., 2., 3.], [-2., 1., 4.]], dtype=torch.float64)
    origins = root[:, None, :].repeat(1, 5, 1)
    centers = origins.clone()
    origins[:, env.fingertip_body_ids, 0] += torch.tensor([.01, .02, .03, .04])
    centers[:, env.fingertip_body_ids, 1] += torch.tensor([.05, .06, .07, .08])
    env.hand = SimpleNamespace(data=SimpleNamespace(
        body_pos_w=origins, body_com_pos_w=centers,
    ))
    env.object = SimpleNamespace(data=SimpleNamespace(root_pos_w=root))
    forces = torch.tensor([
        [[0., 0., 0.], [.01, 0., 0.], [0., -.1, 0.], [.3, 0., -.4]],
        [[0., 0., -.011], [0., .099, 0.], [-.101, 0., 0.], [0., 0., 0.]],
    ], dtype=torch.float64)
    env.fingertip_contact_sensors = [
        SimpleNamespace(data=SimpleNamespace(
            force_matrix_w=forces[:, i, None, None, :],
            friction_forces_w=torch.tensor(
                [[[[0., .03, .04]]], [[[float("nan"), 0., 0.]]]],
                dtype=torch.float64,
            ),
        )) for i in range(4)
    ]
    return env, forces


class ContactPrivInfoTests(unittest.TestCase):
    def test_all_documented_variants(self):
        norms = [[0., .01, .1, .5], [.011, .099, .101, 0.]]
        low_mask = [[0., 0., 1., 1.], [1., 1., 1., 0.]]
        high_mask = [[0., 0., 0., 1.], [0., 0., 1., 0.]]
        for variant, contacts, distances in (
            ("obs0_17", low_mask, [.01, .02, .03, .04]),
            ("obs1_17", norms, [.05, .06, .07, .08]),
            ("obs2_17", high_mask, [.05, .06, .07, .08]),
            ("obs3_17", norms, [.01, .02, .03, .04]),
            ("obs4_17", high_mask, [.01, .02, .03, .04]),
            ("obs_21", None, None),
        ):
            with self.subTest(variant=variant):
                dimension = 21 if variant == "obs_21" else 17
                env, forces = make_env(dimension, variant)
                original = env.priv_info_buf[:, :9].clone()
                obs = env._get_observations()
                self.assertIs(obs["priv_info"], env.priv_info_buf)
                self.assertIs(obs["obs"], env.policy)
                self.assertIs(obs["proprio_hist"], env.history)
                torch.testing.assert_close(obs["priv_info"][:, :9], original)
                if contacts is None:
                    torch.testing.assert_close(obs["priv_info"][:, 9:], forces.reshape(2, 12))
                else:
                    torch.testing.assert_close(
                        obs["priv_info"][:, 9:13], torch.tensor(contacts, dtype=torch.float64),
                    )
                    torch.testing.assert_close(
                        obs["priv_info"][:, 13:17],
                        torch.tensor([distances] * 2, dtype=torch.float64),
                    )
                # Features must be refreshed every observation, including loss of contact.
                for sensor in env.fingertip_contact_sensors:
                    sensor.data.force_matrix_w.zero_()
                updated = env._get_observations()["priv_info"]
                self.assertFalse(updated[:, 9:dimension if dimension == 21 else 13].any())

    def test_legacy_layouts(self):
        for dimension in (9, 13, 17, 21, 25):
            with self.subTest(dimension=dimension):
                env, forces = make_env(dimension)
                original = env.priv_info_buf[:, :9].clone()
                actual = env._get_observations()["priv_info"]
                torch.testing.assert_close(actual[:, :9], original)
                if dimension == 13:
                    expected = [[.05, .06, .07, .08]] * 2
                    torch.testing.assert_close(actual[:, 9:], actual.new_tensor(expected))
                if dimension == 17:
                    torch.testing.assert_close(
                        actual[:, 9:13], (forces.norm(dim=-1) > .05).double(),
                    )
                    torch.testing.assert_close(
                        actual[:, 13:17], actual.new_tensor([[.01, .02, .03, .04]] * 2),
                    )
                if dimension >= 21:
                    torch.testing.assert_close(actual[:, 9:21], forces.reshape(2, 12))
                if dimension == 25:
                    torch.testing.assert_close(
                        actual[:, 21:25], actual.new_tensor([[.05] * 4, [0.] * 4]),
                    )

    def test_invalid_variant_and_dimension(self):
        for variant in ("obs5_17", "", False, ["obs_21"]):
            with self.subTest(variant=variant):
                with self.assertRaisesRegex(ValueError, "contactVariant must be"):
                    make_env(17, variant)
        for variant in ("obs0_17", "obs1_17", "obs2_17", "obs3_17", "obs4_17", "obs_21"):
            with self.subTest(variant=variant):
                with self.assertRaisesRegex(ValueError, "requires hora.privInfoDim="):
                    make_env(9, variant)


if __name__ == "__main__":
    unittest.main()
