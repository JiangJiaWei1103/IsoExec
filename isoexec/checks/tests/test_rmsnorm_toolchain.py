"""Peer agreement cannot admit a compiler that changes an eager/fused pair."""
from importlib import metadata
import unittest
from unittest.mock import patch

from isoexec.checks import Refusal
from isoexec.checks.toolchain import require_native_rmsnorm_toolchain


class RmsnormToolchainTest(unittest.TestCase):
    def test_certified_compiler_is_admitted(self):
        with patch.object(metadata, 'version', return_value='4.5.2'):
            require_native_rmsnorm_toolchain()

    def test_newer_and_source_build_versions_refuse(self):
        for version in ('4.6.2', '0.0.0'):
            with self.subTest(version=version), patch.object(metadata, 'version', return_value=version):
                with self.assertRaisesRegex(Refusal, 'toolchain.native_overrides.dsls.cutedsl:.*requires 4.5.2'):
                    require_native_rmsnorm_toolchain()

    def test_missing_compiler_refuses(self):
        with patch.object(metadata, 'version', side_effect=metadata.PackageNotFoundError):
            with self.assertRaisesRegex(Refusal, 'nvidia-cutlass-dsl=unavailable'):
                require_native_rmsnorm_toolchain()
