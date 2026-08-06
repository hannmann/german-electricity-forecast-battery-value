from __future__ import annotations

from power_value.pipeline import run_pipeline


def main() -> None:
    result = run_pipeline()
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
