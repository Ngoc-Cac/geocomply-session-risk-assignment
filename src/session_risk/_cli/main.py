import argparse

from . import train


def main() -> None:
    parser = argparse.ArgumentParser(prog="session_risk")
    subparsers = parser.add_subparsers(required=True)
    train.register(subparsers)
    args = parser.parse_args()

    try:
        args.handler(args)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
