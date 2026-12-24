from _bootstrap import ROOT  # noqa: F401

from objective3.config import load_config
from objective3.paths import FINAL, ensure_result_dirs
from objective3.reproducibility import environment_report, write_json


def main() -> None:
    ensure_result_dirs()
    seed = int(load_config("base")["project_seed"])
    write_json(FINAL / "environment_report.json", environment_report(seed))
    print(FINAL / "environment_report.json")


if __name__ == "__main__":
    main()

