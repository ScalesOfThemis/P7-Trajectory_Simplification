import random
import shutil
from pathlib import Path

#Make sure to run on preprocessed data
def sample_trajectories(n, seed):
    source = Path("./data/Geolife_out")
    destination = Path(
        "./data/Geolife_subset_{}_seed_{}".format(n, seed)
    )

    trajectories = []

    for p in source.iterdir():
        if p.is_file() and p.name.isdigit():
            trajectories.append(p)

    trajectories = sorted(trajectories)

    rng = random.Random(seed)

    selected = rng.sample(trajectories, n)

    destination.mkdir(parents=True, exist_ok=True)

    for trajectory in selected:
        shutil.copyfile(trajectory, destination / trajectory.name)

    print("Selected {} trajectories".format(n))
    print("Seed: {}".format(seed))
    print("Saved to: {}".format(destination))

    return selected


if __name__ == "__main__":
    sample_trajectories(1000, 67)