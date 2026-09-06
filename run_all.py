"""Run every KV cache demo in order, printing a banner between each."""

import importlib
import pkgutil


def main() -> None:
    names = sorted(
        module.name for module in pkgutil.iter_modules(["demos"])
        if module.name.startswith("demo_")
    )
    for name in names:
        print(f"\n{'=' * 60}\n{name}\n{'=' * 60}")
        importlib.import_module(f"demos.{name}").main()


if __name__ == "__main__":
    main()
