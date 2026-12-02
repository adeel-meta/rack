"""ALL Rack AI-Powered Gym Compliance & Reward Platform Backend."""
import sys
from pathlib import Path

_VENV_SITE = "/home/waisf/Downloads/aegistrade_autonomous_trading_system/.venv/lib/python3.10/site-packages"
if Path(_VENV_SITE).exists() and _VENV_SITE not in sys.path:
    sys.path.insert(0, _VENV_SITE)
