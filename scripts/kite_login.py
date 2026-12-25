"""Get today's Kite access token from the redirect URL / request_token (for scripts or secrets.toml).
Usage:  KITE_API_KEY=... KITE_API_SECRET=... python scripts/kite_login.py "<redirected URL or request_token>"
Tokens expire every morning (~6 AM IST); Zerodha requires a manual login (with 2FA) each day."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trader import kite_provider as KP

key, secret = os.environ["KITE_API_KEY"], os.environ["KITE_API_SECRET"]
if len(sys.argv) < 2:
    print("1) Open:", KP.login_url(key), "\n2) Log in, then re-run this script with the redirected URL (or request_token).")
else:
    token, name = KP.exchange_token(key, secret, sys.argv[1])
    print(f"Hello {name}. Today's token:\nexport KITE_ACCESS_TOKEN={token}")
