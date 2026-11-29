"""Entry point for ``python -m neuro_orch``."""


def main() -> None:
    from neuro_orch.interface.cli import app  # lazy: keeps `import neuro_orch` light

    app()


if __name__ == "__main__":
    main()
