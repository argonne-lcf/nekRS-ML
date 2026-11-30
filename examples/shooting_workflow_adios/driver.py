# general imports
import os
import sys
from omegaconf import DictConfig, OmegaConf
import hydra
import subprocess
import socket
import logging
from time import sleep
from typing import Optional, Tuple
from statistics import harmonic_mean

log = logging.getLogger(__name__)


class ShootingWorkflow:
    """Class for the solution shooting workflow alternating between
    fine-tuning a surrogate from an ongoing simulation and deploying
    the surrogate to shoot the solution forward
    """

    def __init__(self, cfg: DictConfig) -> None:
        self.cfg = cfg
        self.nodelist = []
        self.num_nodes = 1
        self.sim_nodes = ""
        self.train_nodes = ""
        self.inference_nodes = ""
        self.infer_nodes = 0
        self.fine_tune_iter = -1
        self.inference_iter = -1
        self.nekrs_proc = {"name": "nekRS", "process": None, "status": "not running"}
        self.train_proc = {
            "name": "GNN training",
            "process": None,
            "status": "not running",
        }
        self.infer_proc = {
            "name": "GNN inference",
            "process": None,
            "status": "not running",
        }
        self.host = socket.gethostname()
        self.run_dir = os.getcwd()
        jobid = os.getenv("PBS_JOBID").split(".")[0]
        self.log_dir = os.path.join(self.run_dir, f"logs_{jobid}")
        if not os.path.exists(self.log_dir):
            os.mkdir(self.log_dir)

        # Parse the node list from the scheduler
        self.parseNodeList()

        # Split the nodes between the components
        self.assignNodes()

    def parseNodeList(self) -> None:
        """Parse the nodelist from the scheduler"""
        if self.cfg.scheduler == "pbs":
            hostfile = os.getenv("PBS_NODEFILE")
            with open(hostfile) as file:
                self.nodelist = file.readlines()
                self.nodelist = [line.rstrip() for line in self.nodelist]
                self.nodelist = [line.split(".")[0] for line in self.nodelist]
        else:
            sys.exit("Only the PBS scheduler is implemented for now")
        self.num_nodes = len(self.nodelist)

    def assignNodes(self) -> None:
        """Assign the total nodes of the job to the different components.

        Simulation and training are concurrent, so under a clustered
        deployment they take disjoint slices of the nodelist. Inference runs
        afterwards, on its own, so it may use ANY nodes of the job -- how many
        is run_args.infer_nodes, which nrsrun_<system> sets to the whole job
        unless INFER_NODES says otherwise.
        """
        self.infer_nodes = int(self.cfg.run_args.infer_nodes)
        if not 0 < self.infer_nodes <= self.num_nodes:
            sys.exit(
                f"run_args.infer_nodes ({self.infer_nodes}) is outside "
                f"the {self.num_nodes} nodes in the job"
            )
        if self.cfg.deployment == "clustered":
            self.sim_nodes = ",".join(self.nodelist[0 : self.cfg.run_args.sim_nodes])
            self.train_nodes = ",".join(
                self.nodelist[
                    self.cfg.run_args.sim_nodes : self.cfg.run_args.sim_nodes
                    + self.cfg.run_args.ml_nodes
                ]
            )
            log.info(f"nekRS running on {self.cfg.run_args.sim_nodes} nodes:")
            log.info(f"{self.sim_nodes}")
            log.info(f"Training running on {self.cfg.run_args.ml_nodes} nodes:")
            log.info(f"{self.train_nodes}")
        else:
            self.sim_nodes = ",".join(self.nodelist)
            self.train_nodes = str(self.sim_nodes)
            log.info(
                f"nekRS and training running on {self.cfg.run_args.sim_nodes} nodes:"
            )
            log.info(f"{self.sim_nodes}\n")

        # Inference takes the first infer_nodes nodes of the job
        self.inference_nodes = ",".join(self.nodelist[0 : self.infer_nodes])
        log.info(f"Inference running on {self.infer_nodes} nodes:")
        log.info(f"{self.inference_nodes}\n")

    def launchNekRS(self) -> None:
        """Launch the nekRS simulation"""
        cmd = (
            f"mpiexec "
            + f"-n {self.cfg.run_args.simprocs} "
            + f"--ppn {self.cfg.run_args.simprocs_pn} "
            + f"--cpu-bind {self.cfg.run_args.sim_cpu_bind} "
            + f"--hosts {self.sim_nodes} "
        )
        if self.cfg.sim.affinity:
            cmd += f"{self.cfg.sim.affinity} {self.cfg.run_args.simprocs_pn} "
        if self.cfg.debug and self.cfg.system == "aurora":
            cmd += "gdb-oneapi -batch -ex run -ex bt --args "
        cmd += f"{self.cfg.sim.executable} {self.cfg.sim.arguments}"
        log.info("Launching nekRS ...")
        self.nekrs_proc["process"] = subprocess.Popen(
            cmd,
            executable="/bin/bash",
            shell=True,
            stdout=open(
                os.path.join(self.log_dir, f"nekrs_{self.fine_tune_iter}.out"), "wb"
            ),
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            cwd=self.run_dir,
            env=os.environ.copy(),
        )
        self.nekrs_proc["status"] = "running"
        log.info("Done\n")

    def launchTrainer(self) -> None:
        """Launch the GNN trainer"""
        skip = (
            0 if self.cfg.deployment == "clustered" else self.cfg.run_args.simprocs_pn
        )
        cmd = (
            f"mpiexec "
            + f"-n {self.cfg.run_args.mlprocs} "
            + f"--ppn {self.cfg.run_args.mlprocs_pn} "
            + f"--cpu-bind {self.cfg.run_args.ml_cpu_bind} "
            + f"--hosts {self.train_nodes} "
        )
        if self.cfg.train.affinity:
            cmd += f"{self.cfg.train.affinity} {self.cfg.run_args.simprocs_pn} {skip} "
        if self.cfg.debug and self.cfg.system == "aurora":
            cmd += "gdb-oneapi -batch -ex run -ex bt --args "
        cmd += f"python {self.cfg.train.executable} {self.cfg.train.arguments}"
        cmd += f" master_addr={self.train_nodes.split(',')[0]}"
        log.info("Launching GNN training ...")
        self.train_proc["process"] = subprocess.Popen(
            cmd,
            executable="/bin/bash",
            shell=True,
            stdout=open(
                os.path.join(self.log_dir, f"train_{self.fine_tune_iter}.out"), "wb"
            ),
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            cwd=self.run_dir,
            env=os.environ.copy(),
        )
        self.train_proc["status"] = "running"
        log.info("Done\n")

    def launchInference(self) -> None:
        """Launch the GNN model for inference.

        Sized independently of training: nothing constrains the two to the
        same rank count once the graph and the solution checkpoint are
        repartitioned on read.
        """
        skip = 0
        inferprocs = int(self.cfg.run_args.inferprocs)
        inferprocs_pn = int(self.cfg.run_args.inferprocs_pn)
        infer_cpu_bind = self.cfg.run_args.infer_cpu_bind
        log.info(
            f"Inference sizing: {inferprocs} ranks, {inferprocs_pn} per node "
            f"(training used {self.cfg.run_args.mlprocs})"
        )
        cmd = (
            f"mpiexec "
            + f"-n {inferprocs} "
            + f"--ppn {inferprocs_pn} "
            + f"--cpu-bind {infer_cpu_bind} "
            + f"--hosts {self.inference_nodes} "
        )
        if self.cfg.train.affinity:
            cmd += f"{self.cfg.train.affinity} {inferprocs_pn} {skip} "
        cmd += (
            f"python {self.cfg.inference.executable} "
            + f"{self.cfg.inference.arguments} model_dir={self.run_dir}/saved_models/"
            + f" master_addr={self.inference_nodes.split(',')[0]}"
        )
        log.info("Launching GNN inference ...")
        self.infer_proc["process"] = subprocess.Popen(
            cmd,
            executable="/bin/bash",
            shell=True,
            stdout=open(
                os.path.join(self.log_dir, f"infer_{self.inference_iter}.out"), "wb"
            ),
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            cwd=self.run_dir,
            env=os.environ.copy(),
        )
        self.infer_proc["status"] = "running"
        log.info("Done\n")

    def kill_processes(self, processes: list) -> None:
        """Kill processes"""
        for proc in processes:
            if proc["process"] is not None:
                proc["process"].terminate()
                proc["process"].wait()
                log.info(f"Killed process {proc['name']}")

    def poll_processes(self, processes: list, interval: Optional[int] = 5) -> None:
        """Poll the list of processes passed to the function and return
        boolean if all processes are done
        """
        all_finished = False
        failure = False
        finished = 0
        try:
            while not all_finished:
                sleep(interval)
                for proc in processes:
                    if proc["process"] is not None:
                        status = proc["process"].poll()
                        if status is not None:
                            if proc["process"].returncode == 0:
                                proc["status"] = "finished"
                                finished += 1
                                proc["process"] = None
                            else:
                                proc["status"] = "failed"
                                failure = True
                        log.info(f"{proc['name']} status: {proc['status']}")
                if finished == len(processes):
                    all_finished = True
                    log.info("")
                if failure:
                    self.kill_processes(processes)
                    sys.exit(0)
        except KeyboardInterrupt:
            log.info("\nCtrl+C detected!")
            self.kill_processes(processes)
            sys.exit(0)

    def fineTune(self) -> None:
        """Fine-tune the GNN model from the nekRS simulation"""
        self.fine_tune_iter += 1
        self.launchNekRS()
        self.launchTrainer()
        self.poll_processes([self.nekrs_proc, self.train_proc])

    def rollout(self) -> None:
        """Roll-out the surrogate model and advance the solution"""
        self.inference_iter += 1
        self.launchInference()
        self.poll_processes([self.infer_proc])

    def runner(self) -> None:
        """Runner function for the workflow responsible for alternating
        between fine-tuning and inference and deploying the components
        """
        # Fine-tune model
        self.fineTune()

        # Roll-out model and shoot solution forward
        self.rollout()

    def compute_fom_nekrs(self) -> float:
        """Compute the nekRS FOM from reading input and log files"""
        with open(
            f"{self.log_dir}/nekrs_0.out", "r", encoding="utf-8", errors="ignore"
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

    def compute_fom_train(self) -> Tuple[float, float]:
        """Compute the triaing and transfer FOM from reading log files"""
        fom_train = fom_transfer = None
        with open(
            f"{self.log_dir}/train_0.out", "r", encoding="utf-8", errors="ignore"
        ) as fh:
            for l in fh:
                if "FOM_train" in l:
                    fom_train = float(l.split("]:")[-1])
                if "FOM_transfer" in l:
                    fom_transfer = float(l.split("]:")[-1])
        missing = [
            n
            for n, v in (("FOM_train", fom_train), ("FOM_transfer", fom_transfer))
            if v is None
        ]
        if missing:
            raise RuntimeError(
                f"{', '.join(missing)} not found in {self.log_dir}/train_0.out"
            )
        return fom_train, fom_transfer

    def compute_fom_inference(self) -> float:
        """Compute the inference FOM from reading log files"""
        fom_inference = None
        with open(
            f"{self.log_dir}/infer_0.out", "r", encoding="utf-8", errors="ignore"
        ) as fh:
            for l in fh:
                if "FOM_inference" in l:
                    fom_inference = float(l.split("]:")[-1])
        if fom_inference is None:
            raise RuntimeError(
                f"FOM_inference not found in {self.log_dir}/infer_0.out"
            )
        return fom_inference

    def compute_fom(self) -> None:
        """Compute the workflow FOM for the fine tuning and shooting stages"""
        fom_nekrs = self.compute_fom_nekrs()
        fom_train, fom_transfer = self.compute_fom_train()
        fom_inference = self.compute_fom_inference()
        log.info("Workflow FOM:")
        log.info(
            f"\tFOM_nekrs [million mesh nodes x nekRS steps / nekRS time] = {fom_nekrs:.3f}"
        )
        log.info(
            f"\tFOM_train [million graph nodes x train steps / train time] = {fom_train:.3f}"
        )
        log.info(f"\tFOM_transfer [GB / transfer time] = {fom_transfer:.3f}")
        log.info(
            f"\tFOM_inference [million graph nodes x inference steps / inference time] = {fom_inference:.3f}"
        )
        fom_finetune = harmonic_mean([fom_nekrs, fom_train, fom_transfer])
        log.info(f"\tFOM_finetune = {fom_finetune:.3f}")
        dt_ratio = 10.0
        fom_shoot = fom_inference * dt_ratio / fom_nekrs
        log.info(f"\tFOM_shoot = {fom_shoot:.3f}")
        log.info("\n")


## Main function
@hydra.main(version_base=None, config_path="./", config_name="config")
def main(cfg: DictConfig):
    # Initialize workflow class
    workflow = ShootingWorkflow(cfg)

    # Run the workflow
    workflow.runner()

    # Compute and print the FOM
    workflow.compute_fom()

    # Quit
    log.info("Quitting")


## Run main
if __name__ == "__main__":
    main()
