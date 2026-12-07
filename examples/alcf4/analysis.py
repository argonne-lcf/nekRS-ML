import logging
from typing import Optional, Tuple

log = logging.getLogger(__name__)

def compute_fom_nekrs() -> float:
    """Compute the nekRS FOM from reading input and log files"""
    with open(
        f"./nekrs.out", "r", encoding="utf-8", errors="ignore"
    ) as fh:
        for l in fh:
            if "unique number of gridpoints" in l:
                num_nodes = int(l.split(":")[-1].strip())
            if "runtime statistics" in l:
                nekrs_steps = int(l.split("(")[-1].split(" ")[0].split("=")[-1])
            if " solve " in l:
                nekrs_time = float(l.split("solve")[-1].split("s")[0].strip())
            if " udfExecuteStep " in l:
                udf_time = float(
                    l.split("udfExecuteStep")[-1].split("s")[0].strip()
                )
    return (num_nodes / 1.0e6) * nekrs_steps / (nekrs_time - udf_time)

def print_fom() -> None:
    """Compute the workflow FOM for the fine tuning and shooting stages"""
    fom_nekrs = compute_fom_nekrs()
    log.info("Application FOM:")
    log.info(
        f"\tFOM_nekrs [million mesh nodes x nekRS steps / nekRS time] = {fom_nekrs:.3f}"
    )
    log.info("\n")


## Run main
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # Compute and print the FOM
    print_fom()
