"""Initialize Streamlit user configuration and credentials."""

import os
from pathlib import Path


def setup():
    user_home_st = Path.home() / ".streamlit"
    user_home_st.mkdir(parents=True, exist_ok=True)

    cred_file = user_home_st / "credentials.toml"
    with open(cred_file, "w", encoding="utf-8") as f:
        f.write('[general]\nemail = ""\n')

    config_file = user_home_st / "config.toml"
    with open(config_file, "w", encoding="utf-8") as f:
        f.write('[browser]\ngatherUsageStats = false\n\n[server]\nheadless = false\naddress = "localhost"\nport = 8501\n')

    print(f"[OK] Streamlit credentials initialized at {user_home_st}")


if __name__ == "__main__":
    setup()
