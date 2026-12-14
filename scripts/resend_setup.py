#!/usr/bin/env python3
"""Set up a Resend sending domain for FarmGenius auth email.

Resend sends auth email only from a domain you own. This script adds the
domain, prints the DNS records to copy to your DNS host, and checks the
verification status.

Usage (PowerShell or bash):

  RESEND_API_KEY=re_... python scripts/resend_setup.py --status
  RESEND_API_KEY=re_... python scripts/resend_setup.py --domain mail.example.com
  RESEND_API_KEY=re_... python scripts/resend_setup.py --verify mail.example.com

The key is read from RESEND_API_KEY. Do not commit the key.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

API = "https://api.resend.com"


def call(method: str, path: str, key: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        API + path,
        data=data,
        method=method,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": "FarmGenius-resend-setup/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode() or "{}")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        raise SystemExit(f"Resend API error {exc.code}: {detail}") from exc


def print_records(domain: dict) -> None:
    records = domain.get("records") or []
    if not records:
        print("No DNS records returned yet. Run --status again in a minute.")
        return
    print(f"\nDNS records for {domain.get('name')} (add these at your DNS host):\n")
    for rec in records:
        print(f"  {rec.get('record'):5} {rec.get('name')}")
        print(f"        {rec.get('value')}")
        if rec.get("priority") is not None:
            print(f"        priority {rec.get('priority')}")
        print(f"        status: {rec.get('status')}")
    print("\nWait for status 'verified', then set the Supabase SMTP settings.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", help="Domain to add, e.g. mail.example.com")
    parser.add_argument("--verify", help="Ask Resend to re-check this domain")
    parser.add_argument("--status", action="store_true", help="List domains and status")
    args = parser.parse_args()

    key = os.environ.get("RESEND_API_KEY", "").strip()
    if not key:
        print("Set RESEND_API_KEY first, e.g. RESEND_API_KEY=re_... python scripts/resend_setup.py --status")
        return 2

    if args.status:
        data = call("GET", "/domains", key)
        domains = data.get("data") or []
        if not domains:
            print("No domains yet. Add one with --domain mail.example.com")
            return 0
        for dom in domains:
            print(f"{dom.get('name')}: {dom.get('status')}")
        return 0

    if args.domain:
        dom = call("POST", "/domains", key, {"name": args.domain, "region": "us-east-1"})
        print(f"Added {dom.get('name')} (id {dom.get('id')}).")
        print_records(dom)
        return 0

    if args.verify:
        call("POST", f"/domains/{args.verify}/verify", key)
        print(f"Verification started for {args.verify}. Run --status in a few minutes.")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
