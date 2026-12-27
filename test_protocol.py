"""Run: python -m unittest -v test_protocol   (evidence for the security claims)"""
import unittest
from protocol import RSUVerifier, make_pseudonym, make_request


class TestProtocol(unittest.TestCase):
    def setUp(self):
        self.did, self.sk, pk = make_pseudonym()
        self.ledger, self.revoked = {self.did: pk}, set()
        self.rsu = RSUVerifier(7, self.ledger, self.revoked)

    def req(self, **kw):
        return make_request(self.did, kw.get("sk", self.sk), 7, b"hello", now=1000.0)

    def check(self, request, expected, now=1000.1):
        self.assertEqual(self.rsu.verify(request, now=now)[1], expected)

    def test_valid(self):
        self.check(self.req(), "ok")

    def test_replay(self):
        r = self.req(); self.check(r, "ok"); self.check(r, "replay")

    def test_stale(self):
        self.check(self.req(), "stale", now=1010.0)

    def test_tampered_message(self):
        r = self.req(); r["msg"] = b"evil"; self.check(r, "bad_signature")

    def test_impersonation(self):
        self.check(self.req(sk=make_pseudonym()[1]), "bad_signature")

    def test_unregistered_sybil_identity(self):
        did, sk, _ = make_pseudonym()
        self.check(make_request(did, sk, 7, b"x", now=1000.0), "unknown_did")

    def test_revoked_even_when_cached(self):
        self.check(self.req(), "ok"); self.revoked.add(self.did); self.check(self.req(), "revoked")

    def test_redirected_to_other_rsu(self):
        r = self.req(); r["rsu"] = 8; self.check(r, "wrong_rsu")


if __name__ == "__main__":
    unittest.main()
