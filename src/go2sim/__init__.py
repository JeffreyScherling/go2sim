import argparse

from .controller import Go2Simulation
from .design import DEFAULT_SET, available_sets


def main():
    parser = argparse.ArgumentParser(prog="go2sim")
    parser.add_argument(
        "--set",
        dest="design_set",
        choices=available_sets(),
        default=DEFAULT_SET,
        help="Design aus design/sets/ (Standard: %(default)s)",
    )
    arguments = parser.parse_args()

    simulation = Go2Simulation(arguments.design_set)
    simulation.run()


if __name__ == "__main__":
    main()
