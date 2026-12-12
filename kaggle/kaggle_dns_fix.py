"""Usage: .kaggle-venv/Scripts/python kaggle/kaggle_dns_fix.py kernels output <user>/<kernel> -p <dir>
(for networks whose DNS cannot resolve www.kaggleusercontent.com)."""
# run the Kaggle CLI with one host resolved to an IP (local DNS cannot resolve it); process-local only
import socket, sys
_orig = socket.getaddrinfo
MAP = {"www.kaggleusercontent.com": "35.190.26.106"}
def gai(host, *a, **k):
    return _orig(MAP.get(host, host), *a, **k)
socket.getaddrinfo = gai
from kaggle.cli import main
sys.argv = ["kaggle"] + sys.argv[1:]
main()
