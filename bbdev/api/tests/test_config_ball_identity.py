import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "bbdev/api/steps/config/scripts/2_parameter_derivation.py"
SPEC = importlib.util.spec_from_file_location("cube_config_derivation", SCRIPT)
DERIVE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DERIVE)
EXPAND_SPEC = importlib.util.spec_from_file_location(
    "cube_config_expansion", SCRIPT.with_name("1_toml2json.py")
)
EXPAND = importlib.util.module_from_spec(EXPAND_SPEC)
EXPAND_SPEC.loader.exec_module(EXPAND)


class BallIdentityTest(unittest.TestCase):
    def test_declared_identity_supports_software_before_rtl(self):
        with TemporaryDirectory() as directory:
            self.assertEqual(
                DERIVE.ball_class(Path(directory), "examples.balls.cube.CubeBall"),
                ("examples.balls.cube", "CubeBall"),
            )

    def test_invalid_declarations_fail(self):
        for identity in ("", "CubeBall", "a..CubeBall", "a/b.CubeBall", 1):
            with self.subTest(identity=identity), self.assertRaisesRegex(
                ValueError, "invalid declared rtl_class"
            ):
                DERIVE.ball_class(Path("cube"), identity)

    def test_existing_component_keeps_discovered_identity(self):
        self.assertEqual(
            DERIVE.ball_class(REPO / "examples/prefab/balls/transpose"),
            ("examples.balls.transpose", "TransposeBall"),
        )

    def test_cube_host_declares_its_identity_without_rtl(self):
        config = EXPAND.ball2json(
            REPO / "examples/prefab/balls/cube/configs/default.toml"
        )
        (ball,) = config["ball"]["balldomain"]["balls"]
        self.assertEqual(ball["rtl_class"], "examples.balls.cube.CubeBall")
        host = config["ball"]["host"]
        self.assertEqual(host["bank"]["num"], 32)
        self.assertEqual(host["bank"]["requestPorts"], 19)
        self.assertFalse(host["bankAliasEnable"])
        self.assertFalse(host["subRob"]["enable"])

    def test_cube_device_and_host_share_instruction_contract(self):
        config = EXPAND.config2json(
            REPO / "examples/designs/toy/devices/toy/configs/ToyCubeConfig.toml",
            "device",
            "toy",
        )
        accelerator = config["device"]["harts"][0]["accelerator"]
        from ball_normalize import normalize_ball_domain

        domain = normalize_ball_domain(accelerator)
        (ball,) = domain["balls"]
        standalone = EXPAND.ball2json(
            REPO / "examples/prefab/balls/cube/configs/default.toml"
        )
        (host_ball,) = standalone["ball"]["balldomain"]["balls"]
        self.assertEqual(ball["instructions"], host_ball["instructions"])
        self.assertEqual(ball["port"], host_ball["port"])
        self.assertEqual(ball["port"]["inBW"], 18)
        self.assertEqual(
            [instruction["mnemonic"] for instruction in ball["instructions"]],
            ["CLEAR_PE", "LOAD_PE", "MXMM", "QUANTIZE"],
        )
        self.assertEqual(accelerator["memdomain"]["bank"]["num"], 32)
        self.assertEqual(accelerator["memdomain"]["bank"]["requestPorts"], 19)
        self.assertFalse(accelerator["frontend"]["subRobEnable"])
        quantize = next(i for i in ball["instructions"] if i["mnemonic"] == "QUANTIZE")
        self.assertEqual(quantize["funct7"], 38)


if __name__ == "__main__":
    unittest.main()
