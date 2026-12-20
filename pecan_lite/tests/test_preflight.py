"""Tests for preflight.py: distro detection, hints, GPU sizing and readiness report."""
from __future__ import annotations

import unittest
from unittest import mock

from pecan_lite import preflight, sandbox


class PreflightHelpers(unittest.TestCase):
    def test_parse_os_release(self):
        parsed = preflight.parse_os_release(
            '# comment\nNAME="Ubuntu"\nID=ubuntu\nID_LIKE=debian\nPRETTY_NAME="Ubuntu 24.04.1 LTS"\n'
        )
        self.assertEqual(parsed["ID"], "ubuntu")
        self.assertEqual(parsed["PRETTY_NAME"], "Ubuntu 24.04.1 LTS")

    def test_distro_bwrap_hints(self):
        ubuntu = {
            "platform": "linux", "distro_id": "ubuntu", "distro_like": "debian",
            "in_container": False, "is_root": False, "apparmor_restrict_userns": "1",
        }
        hint = preflight.distro_bwrap_hint(ubuntu)
        self.assertIn("apt-get install -y bubblewrap", hint)
        self.assertIn("apparmor_restrict_unprivileged_userns=0", hint)

        rhel = {"platform": "linux", "distro_id": "rocky", "distro_like": "rhel centos fedora", "in_container": False}
        self.assertIn("dnf install -y bubblewrap", preflight.distro_bwrap_hint(rhel))

        arch = {"platform": "linux", "distro_id": "arch", "distro_like": "", "in_container": False}
        self.assertIn("pacman -S bubblewrap", preflight.distro_bwrap_hint(arch))

        docker = {"platform": "linux", "distro_id": "debian", "distro_like": "", "in_container": True}
        self.assertIn("--privileged", preflight.distro_bwrap_hint(docker))

        self.assertEqual(preflight.distro_bwrap_hint({"platform": "darwin"}), "")

    def test_gpu_recommendations(self):
        self.assertIn("No CUDA GPU", preflight.gpu_recommendation([]))
        self.assertIn("40GB class", preflight.gpu_recommendation([{"index": 0, "name": "A100", "vram_gb": 40.0}]))
        self.assertIn("80GB class", preflight.gpu_recommendation([{"index": 0, "name": "A100", "vram_gb": 80.0}]))
        self.assertIn("24GB class", preflight.gpu_recommendation([{"index": 0, "name": "RTX 4090", "vram_gb": 24.0}]))

    def test_run_preflight_ready_and_not_ready(self):
        fake_box = sandbox.Sandbox("bwrap", "/usr/bin/bwrap", (("/usr", None),))
        fake_os = {"platform": "linux", "distro_name": "Ubuntu 24.04", "distro_id": "ubuntu", "distro_like": "debian",
                   "release": "6.8.0", "machine": "x86_64", "python": "3.12.0", "uid": 1000, "is_root": False,
                   "in_container": False, "apparmor_restrict_userns": "1"}
        with (
            mock.patch.object(preflight, "detect_os_info", return_value=fake_os),
            mock.patch.object(preflight, "check_packages", side_effect=[
                [("openai", "1.0"), ("datasets", "2.20"), ("python-dateutil", "2.9")],
                [("torch", "2.5"), ("vllm", None)],
            ]),
            mock.patch.object(preflight, "detect_gpus", return_value=[{"index": 0, "name": "A100-PCIE-40GB", "vram_gb": 40.0}]),
            mock.patch.object(sandbox, "_detect", return_value=(fake_box, None)),
            mock.patch.object(preflight, "check_shell_tools", return_value=[]),
            mock.patch.object(preflight, "check_oolong_cache", return_value={"validation": 1300, "test": 5200}),
        ):
            ok, text = preflight.run_preflight()
        self.assertTrue(ok)
        self.assertIn("Result: READY", text)
        self.assertIn("A100-PCIE-40GB", text)

        with (
            mock.patch.object(preflight, "detect_os_info", return_value=fake_os),
            mock.patch.object(preflight, "check_packages", side_effect=[
                [("openai", "1.0"), ("datasets", None), ("python-dateutil", "2.9")],
                [],
            ]),
            mock.patch.object(preflight, "detect_gpus", return_value=[]),
            mock.patch.object(sandbox, "_detect", return_value=(None, "bubblewrap (bwrap) is not installed.")),
            mock.patch.object(preflight, "check_shell_tools", return_value=[]),
        ):
            ok, text = preflight.run_preflight(skip_data=True)
        self.assertFalse(ok)
        self.assertIn("Result: NOT READY", text)
        self.assertIn("Core packages missing: datasets", text)
        self.assertIn("apt-get install -y bubblewrap", text)


if __name__ == "__main__":
    unittest.main()
