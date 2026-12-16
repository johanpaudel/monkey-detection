"""Pilot boundaries only. Never mounted in the local demo or given real tokens by tests."""

from dataclasses import dataclass
from ipaddress import ip_address, ip_network
from time import time


@dataclass(frozen=True)
class Destination:
    site: str
    address: str
    port: int
    profile: str


def approved_destination(candidate, inventory, site_subnets):
    """Only literal, provisioned unicast camera addresses. Call at each connect."""
    if candidate not in inventory or candidate.site not in site_subnets:
        raise ValueError("Unprovisioned camera")
    ip = ip_address(candidate.address)
    subnet = ip_network(site_subnets[candidate.site])
    private = any(
        ip in ip_network(cidr)
        for cidr in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7")
    )
    if (
        not private
        or ip not in subnet
        or ip in (subnet.network_address, subnet.broadcast_address)
        or "%" in candidate.address
        or not 1 <= candidate.port <= 65535
        or candidate.profile not in ("main", "sub")
    ):
        raise ValueError("Invalid destination")
    return str(ip), candidate.port


def verified_subject(token, project, privileged=False, *, verifier=None):
    """Firebase Admin SDK checks the signature, revocation and registered claims.
    Caller must also bind the returned subject to a trusted local active account.
    """
    if not project or not token:
        raise PermissionError("Identity unavailable")
    if verifier is None:
        from firebase_admin.auth import verify_id_token

        verifier = verify_id_token
    try:
        claims = verifier(token, check_revoked=True)
        now = time()
        uid = claims["sub"]
        if (
            not isinstance(uid, str)
            or not 1 <= len(uid) <= 128
            or claims["iss"] != "https://securetoken.google.com/" + project
            or claims["aud"] != project
            or claims["email_verified"] is not True
            or not claims["iat"] <= now < claims["exp"]
            or not 0 < claims["auth_time"] <= now
            or (
                privileged
                and (
                    not claims["firebase"].get("sign_in_second_factor")
                    or now - claims["auth_time"] > 900
                )
            )
        ):
            raise PermissionError
        return uid
    except Exception:
        raise PermissionError("Identity unavailable") from None
