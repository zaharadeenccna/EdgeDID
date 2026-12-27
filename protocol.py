"""The corrected authentication protocol (Algorithm 1) with real cryptography."""
import hashlib, os, struct, time
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

ALG = ec.ECDSA(hashes.SHA256())
FRESHNESS_S = 2.0


def make_pseudonym():
    """Each pseudonym has its own independent key pair."""
    sk = ec.generate_private_key(ec.SECP256R1())
    pk = sk.public_key()
    raw = pk.public_bytes(serialization.Encoding.X962,
                          serialization.PublicFormat.CompressedPoint)
    return hashlib.sha256(raw).digest()[:16], sk, pk


def signed_bytes(did, t, nonce, rsu_id, msg):
    return b"EdgeDID-v1" + did + struct.pack(">dI", t, rsu_id) + nonce + hashlib.sha256(msg).digest()


def make_request(did, sk, rsu_id, msg, now=None):
    t, nonce = time.time() if now is None else now, os.urandom(8)
    return {"did": did, "t": t, "nonce": nonce, "rsu": rsu_id, "msg": msg,
            "sig": sk.sign(signed_bytes(did, t, nonce, rsu_id, msg), ALG)}


class RSUVerifier:
    def __init__(self, rsu_id, ledger, revoked):
        self.rsu_id, self.ledger, self.revoked = rsu_id, ledger, revoked
        self.cache, self.seen = {}, {}

    def verify(self, r, now=None):
        now = time.time() if now is None else now
        if r["rsu"] != self.rsu_id:
            return False, "wrong_rsu"
        if abs(now - r["t"]) > FRESHNESS_S:
            return False, "stale"
        self.seen = {k: v for k, v in self.seen.items() if now - v <= FRESHNESS_S}
        key = (r["did"], r["nonce"])
        if key in self.seen:
            return False, "replay"
        if r["did"] in self.revoked:            # checked on every request, even if cached
            return False, "revoked"
        pk = self.cache.get(r["did"]) or self.ledger.get(r["did"])
        if pk is None:
            return False, "unknown_did"
        try:
            pk.verify(r["sig"], signed_bytes(r["did"], r["t"], r["nonce"], r["rsu"], r["msg"]), ALG)
        except InvalidSignature:
            return False, "bad_signature"
        self.seen[key] = r["t"]                  # only verified requests enter state
        self.cache[r["did"]] = pk
        return True, "ok"
