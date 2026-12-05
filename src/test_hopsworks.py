"""Phase 2 Step 1 - Hopsworks login test only. No features yet.
Run: python src/test_hopsworks.py
Success = prints HOPSWORKS PASS and the project name.

What is Hopsworks? A Feature Store is one shared place where your
project saves its clean features, so training and forecasting both
read the same numbers. This step only checks you can log in to it.

How it works: hopsworks.login() connects to Hopsworks Serverless
with your API key, then project.get_feature_store() opens the
Feature Store for that project. If either step fails, nothing is
created or saved.
"""
import os

import hopsworks

from config import HOPSWORKS_API_KEY, HOPSWORKS_PROJECT, HOPSWORKS_HOST, HOPSWORKS_PORT


def main():
    print("--- Hopsworks ---")
    if not HOPSWORKS_API_KEY or HOPSWORKS_API_KEY.startswith("your_"):
        print("SKIP: set HOPSWORKS_API_KEY in .env first")
        print("Get it at: https://app.hopsworks.ai/ -> your project -> API key")
        return False
    # Your cluster is eu-west (shown on the dashboard), so log in
    # with that host + port, as in the Hopsworks Quick Start code.
    # Try the key from .env first; fall back to the documented
    # plain hopsworks.login(), which asks for the key itself.
    try:
        project = hopsworks.login(
            host=HOPSWORKS_HOST, port=HOPSWORKS_PORT,
            api_key_value=HOPSWORKS_API_KEY,
        )
    except TypeError:
        project = hopsworks.login()
    print("Connected to project:", project.name)
    if HOPSWORKS_PROJECT and project.name != HOPSWORKS_PROJECT:
        print("Note: Hopsworks project is", project.name,
              "but .env says", HOPSWORKS_PROJECT,
              "- update HOPSWORKS_PROJECT in .env to match.")
    fs = project.get_feature_store()
    print("Feature Store:", fs)
    print("\nResult: HOPSWORKS PASS - login works")
    return True


if __name__ == "__main__":
    main()
