"""Make repeatable synthetic text for engine correctness and throughput tests."""

import argparse
import random
import string
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def stories(count, seed):
    randomizer = random.Random(seed)
    # The generated words exercise byte-level BPE without a network connection.
    words = ["".join(randomizer.choices(string.ascii_lowercase, k=length))
             for length in range(3, 12) for _ in range(400)]
    for _ in range(count):
        hero, town, item, animal = randomizer.choices(words, k=4)
        narrative = (f"One morning, {hero} came to the town of {town}. A small {animal} was waiting. "
                     f"They found a {item} by the river. The sun was warm, and the forest was quiet. "
                     f"At dusk, {hero} followed the {animal} home. ")
        yield narrative + " ".join(randomizer.choices(words, k=15)) + "."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    for split, count, seed in [("train", 8000, 917), ("valid", 1000, 931)]:
        path = args.directory / f"{split}.parquet"
        pq.write_table(pa.table({"text": list(stories(count, seed))}), path)


if __name__ == "__main__":
    main()
