import isaacgym

from quadruped_rl.envs import *
from quadruped_rl.scripts.train import train
from quadruped_rl.utils import get_args


def main():
    args = get_args()
    if args.task not in ("primuus", "primuus_obstacles", "primuus_printed_legs"):
        raise ValueError(
            "Primuus entry point accepts --task primuus, primuus_obstacles, or primuus_printed_legs"
        )
    train(args)


if __name__ == "__main__":
    main()
