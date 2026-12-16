from time import time
from unittest import TestCase
from unittest.mock import Mock, patch

from backend.pilot import Destination, approved_destination, verified_subject
from monkey_detector.pilot import LocalDetector


class Boundaries(TestCase):
    def test_address_policy(self):
        sites = {"a": "10.40.0.0/24", "b": "fd80:1::/64"}
        good = Destination("a", "10.40.0.8", 554, "sub")
        ipv6 = Destination("b", "fd80:1::2", 554, "sub")
        for record in (good, ipv6):
            self.assertEqual(
                approved_destination(record, [good, ipv6], sites), (record.address, 554)
            )
        for addr in (
            "127.0.0.1",
            "::1",
            "169.254.169.254",
            "10.40.1.7",
            "example.com",
            "file:///a",
            "::ffff:10.40.0.8",
        ):
            entry = Destination("a", addr, 554, "main")
            with self.assertRaises(ValueError):
                approved_destination(entry, [entry], sites)
        with self.assertRaises(ValueError):
            approved_destination(good, [], sites)

    def test_identity_fails_closed(self):
        now = time()
        claims = dict(
            sub="employee",
            iss="https://securetoken.google.com/project",
            aud="project",
            email_verified=True,
            iat=now - 60,
            exp=now + 120,
            auth_time=now - 120,
            firebase={"sign_in_second_factor": "totp"},
        )
        verifier = Mock(return_value=claims)
        self.assertEqual(
            verified_subject("fixture", "project", True, verifier=verifier), "employee"
        )
        verifier.assert_called_once_with("fixture", check_revoked=True)
        for bad in [
            dict(firebase={}),
            dict(auth_time=now - 901),
            dict(iss="other"),
            dict(aud="other"),
            dict(email_verified=False),
            dict(exp=now - 1),
        ]:
            verifier.return_value = claims | bad
            with self.assertRaises(PermissionError):
                verified_subject("fixture", "project", True, verifier=verifier)
        verifier.side_effect = RuntimeError()
        with self.assertRaises(PermissionError):
            verified_subject("fixture", "project", verifier=verifier)

    def test_untrusted_weights_never_loaded(self):
        from io import BytesIO

        with patch("monkey_detector.pilot.Path") as path:
            path.return_value.is_symlink.return_value = False
            path.return_value.open.return_value = BytesIO(b"fixture")
            with self.assertRaisesRegex(ValueError, "verification"):
                LocalDetector("mismatch", "test")
