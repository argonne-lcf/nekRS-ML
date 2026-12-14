import subprocess
from pathlib import Path
import os.path

import reframe as rfm
import reframe.utility.sanity as sn
from core import CompileOnlyTest, RunOnlyTest


def reframe_dir():
    return Path(__file__).parent.resolve()


def lst2cmd(l):
    return " ".join(l)


def grep(pattern, file):
    return subprocess.run(
        [
            "grep",
            "-i",
            pattern,
            file,
        ],
        capture_output=True,
        text=True,
        check=True,
    )


def init_missing_args(args):
    def init_value(key, dval):
        if key not in args:
            args[key] = dval

    init_value("time", "01:00")

    init_value("model", "dist-gnn")
    if args["model"] == "sr-gnn":
        init_value("epochs", 1)
        init_value("n_element_neighbors", 0)
        init_value("n_messagePassing_layers", 2)

    init_value(
        "deployment",
        "offline" if args["test_type"] == "offline" else "colocated",
    )
    init_value("client", "posix")
    init_value("db_nodes", 1)

    return args


def validate_args(args):
    def validate_value(key, valid_values, allow_empty=False):
        if allow_empty and key not in args:
            return
        if args[key] not in valid_values:
            raise ValueError(
                f"Input '{key}' has an invalid value: {args[key]}, "
                f"valid values are: {valid_values}"
            )

    if args["test_type"] == "online":
        # deployment must be colocated or clustered for online cases.
        validate_value("deployment", ["colocated", "clustered"])
    else:
        validate_value("deployment", ["clustered", "colocated", "offline"])
    validate_value("model", ["dist-gnn", "sr-gnn"])
    validate_value("ml_task", ["train", "inference"], allow_empty=True)
    validate_value("client", ["smartredis", "adios", "posix"])

    return args


class SmartRedisBuild(CompileOnlyTest):
    def __init__(self):
        super().__init__()
        self.descr = "SmartRedis build"
        self.maintainers = ["tratnayaka@anl.gov"]

    @run_before("compile")
    def configure_buld(self):
        self.sourcesdir = "https://github.com/CrayLabs/SmartRedis.git"
        self.build_system = "Make"
        self.build_system.cc = self.current_environ.cc
        self.build_system.cxx = self.current_environ.cxx
        self.build_system.ftn = self.current_environ.ftn
        self.build_system.flags_from_environ = False
        # For SmartRedis, actual build parallelization is set with `NRPOC` environment variable.
        self.build_system.max_concurrency = 1
        self.build_system.options = ["lib"]

        self.prebuild_cmds += [
            f"export NPROC={self.current_partition.extras['ranks_per_node']}"
        ]

    @property
    def install_path(self):
        return os.path.join(f"{self.stagedir}", "install")


class NekRSBuild(CompileOnlyTest):
    commit = variable(str, value="main")
    smartredis_build = fixture(SmartRedisBuild, scope="environment")

    def __init__(self):
        super().__init__()
        self.descr = "nekRS-ML build"
        self.maintainers = ["kris.rowe@anl.gov", "tratnayaka@anl.gov"]

    @property
    def install_path(self):
        return os.path.join(f"{self.stagedir}", "install")

    @property
    def binary_path(self):
        return os.path.join(self.install_path, "bin")

    @run_before("compile")
    def configure_build(self):
        self.sourcesdir = "https://github.com/argonne-lcf/nekRS-ML.git"
        self.build_system = "CMake"
        self.build_system.cc = self.current_environ.cc
        self.build_system.cxx = self.current_environ.cxx
        self.build_system.ftn = self.current_environ.ftn
        self.build_system.flags_from_environ = False
        self.build_system.builddir = "build"
        self.build_system.make_opts = ["install"]
        self.build_system.config_opts = [
            f"-DCMAKE_INSTALL_PREFIX={self.install_path}",
            "-DENABLE_SMARTREDIS=ON",
            f"-DSMARTREDIS_INSTALL_DIR={self.smartredis_build.install_path}",
            "-DENABLE_ADIOS=ON",
            "-DPython_ROOT=${python_root}",
            "-DADIOS2_INSTALL_DIR=${adios2_root}",
        ]

        self.build_system.max_concurrency = self.current_partition.extras[
            "ranks_per_node"
        ]
        # Update the concurrency from login partition if that exists.
        for part in self.current_system.partitions:
            if part.name == "login":
                self.build_system.max_concurrency = part.extras[
                    "ranks_per_node"
                ]

        self.prebuild_cmds += [
            "git fetch",
            f"git checkout {self.commit}",
            f"export CC={self.build_system.cc}",
            f"export CXX={self.build_system.cxx}",
            f"export FC={self.build_system.ftn}",
            "export python_root=${PYTHON_ROOT:-$(dirname $(dirname $(realpath `which python3`)))}",
            'export adios2_root=${ADIOS2_ROOT:-""}',
        ]

    @sanity_function
    def validate_build(self):
        nekrs_binary = os.path.join(self.binary_path, "nekrs")
        return sn.assert_true(
            os.path.isfile(nekrs_binary),
            f"nekrs binary could not be found in path {nekrs_binary}",
        )


class NekRSMLTest(RunOnlyTest):
    nekrs_build = fixture(NekRSBuild, scope="environment")

    def __init__(self, **args):
        for arg in ["case", "directory", "nn", "rpn", "time_dependency"]:
            if arg not in args:
                raise KeyError(f"Required kwarg {arg} was not found.")

        super().__init__(args["nn"], args["rpn"])

        # Initialize missing arguments with default values from setup_case script.
        self.ml_args = init_missing_args(args)

        # Initialize reframe fields.
        self.descr = f"NekRS-ML {self.test_type} test"
        self.maintainers = ["tratnayaka@anl.gov", "kris.rowe@anl.gov"]
        self.tags = {"all", self.model, self.case, self.time_dependency}
        self.readonly_files = [f"{self.case}.re2"]

    @property
    def case(self):
        return self.ml_args["case"]

    @property
    def case_dir(self):
        return self.ml_args["directory"]

    @property
    def test_type(self):
        return self.ml_args["test_type"]

    @property
    def time_dependency(self):
        return self.ml_args["time_dependency"]

    @property
    def target_loss(self):
        return self.ml_args["target_loss"]

    @property
    def model(self):
        return self.ml_args["model"]

    @property
    def client(self):
        return self.ml_args["client"]

    @property
    def client_prefix(self):
        return "ssim_" if self.client == "smartredis" else ""

    @property
    def deployment(self):
        return self.ml_args["deployment"]

    @property
    def nn(self):
        return self.ml_args["nn"]

    @property
    def rpn(self):
        return self.num_tasks_per_node

    @property
    def mpiexec(self):
        return (
            self.job.launcher.command(self.job)
            + self.job.launcher.options
            + ["--"]
        )

    def order(self, p):
        pf = f"{self.case}.par"
        txt = grep(p, os.path.join(self.sourcesdir, pf))
        if txt is None:
            raise ValueError(f"Expected pattern '{p}' not found in {pf}")
        return int(txt.stdout.split()[2])

    @property
    def gnn_order(self):
        return self.order("gnnPolynomialOrder")

    @property
    def sim_order(self):
        return self.order("polynomialOrder")

    # How the allocation is divided between the simulation and the ML trainer
    # depends on the deployment:
    #   offline    the two run as separate, sequential steps, so each one gets
    #              the whole allocation.
    #   colocated  the two run concurrently on the same nodes, so every node's
    #              ranks are split between them.
    #   clustered  the two run concurrently on disjoint nodes, so each one takes
    #              all the ranks of the nodes it is given.

    @property
    def ml_rpn(self):
        if self.deployment == "colocated":
            return int(self.rpn / 2)
        return self.rpn

    @property
    def sim_rpn(self):
        if self.deployment == "offline":
            return self.rpn
        return self.rpn - self.ml_rpn

    @property
    def db_rpn(self):
        return len(self.db_cpu_ids.split(","))

    @property
    def ml_nn(self):
        if self.deployment == "clustered":
            return int(self.nn / 2)
        return self.nn

    @property
    def sim_nn(self):
        if self.deployment in ("offline", "colocated"):
            return self.nn
        return self.nn - self.ml_nn

    @property
    def db_nn(self):
        return self.ml_args["db_nodes"]

    @property
    def sim_ranks(self):
        return self.sim_nn * self.sim_rpn

    @property
    def ml_ranks(self):
        return self.ml_nn * self.ml_rpn

    @property
    def sim_cpu_ids(self):
        return self.current_partition.extras["cpu_bind_list"].split(":")[
            : self.sim_rpn
        ]

    @property
    def ml_cpu_ids(self):
        return self.current_partition.extras["cpu_bind_list"].split(":")[
            self.sim_rpn :
        ]

    @property
    def db_cpu_ids(self):
        return self.current_partition.extras["db_bind_list"]

    @property
    def venv_path_prefix(self):
        return os.path.join(self.stagedir, f"_env")

    @property
    def venv_path(self):
        return self.venv_path_prefix + f"_{self.model}_{self.client}"

    @property
    def gnn_dir(self):
        return os.path.join(self.nekrs_home, "3rd_party", "gnn", self.model)

    @property
    def setup_case_path(self):
        return os.path.join(Path(self.nekrs_home), "bin", "ml", "setup_case")

    @property
    def system(self):
        return self.current_system.name

    @run_after("setup")
    def set_paths_exec(self):
        self.nekrs_home = os.path.realpath(self.nekrs_build.install_path)
        self.nekrs_binary = os.path.join(self.nekrs_build.binary_path, "nekrs")
        self.sourcesdir = os.path.join(
            self.nekrs_home, "examples", self.case_dir
        )

    def set_environment(self):
        self.env_vars |= {
            "LD_LIBRARY_PATH": f"$LD_LIBRARY_PATH:{self.nekrs_home}/lib",
            "NEKRS_HOME": self.nekrs_home,
        }

    def adios2_pythonpath_cmds(self):
        """Put the ADIOS2 Python bindings shipped by the build on the path.

        The bindings are installed under NEKRS_HOME/lib/python<X.Y>/
        site-packages, which nothing else adds -- not the frameworks
        module, and not the venv setup_case builds. Any test whose
        Python side touches ADIOS2 needs this, whether that is the
        trainer (AdiosSource) or repartition.cli; without it the import
        in repartition.sources.open_bp_read raises ModuleNotFoundError.

        The interpreter version is resolved at job time rather than
        here: the version that matters is the one the venv activated a
        few commands earlier, not whichever ReFrame happens to run on.
        """
        return [
            "py_version=`python --version`",
            "parsed_version=$(echo ${py_version#Python } | awk -F. '{print $1\".\"$2}')",
            "export PYTHONPATH=$PYTHONPATH:${NEKRS_HOME}/lib/python${parsed_version}/site-packages",
        ]

    def set_launcher_options(self, nn=None, rpn=None):
        cpu_bind_list = self.current_partition.extras["cpu_bind_list"]
        rpn_ = rpn if rpn is not None else self.num_tasks_per_node
        nn_ = nn if nn is not None else self.num_nodes
        self.job.launcher.options = [
            f"-np {nn_ * rpn_}",
            f"-ppn {rpn_}",
            f"--cpu-bind=list:{cpu_bind_list}",
        ]

    def validate_deployment(self):
        # For a colocated deployment the simulation and the ML trainer share the
        # same node, so the node's ranks are split between them (ml_rpn = rpn//2).
        # With rpn=1 this leaves zero ranks for the trainer (mlprocs=0), which
        # launches the train step with an empty 'mpiexec --np --ppn ...' and
        # fails. Fail fast here with a clear message instead.
        if self.deployment == "colocated":
            if self.ml_rpn < 1 or self.sim_rpn < 1:
                raise ValueError(
                    f"Colocated deployment requires at least 2 ranks per node "
                    f"(got rpn={self.rpn}): the simulation and the ML trainer "
                    f"share a node, giving sim_rpn={self.sim_rpn} and "
                    f"ml_rpn={self.ml_rpn}. Both must be >= 1."
                )

    @run_before("run")
    def setup_run(self):
        self.validate_deployment()
        self.set_environment()
        self.set_launcher_options()

    @property
    def nekrs_exec_opts(self):
        backend = self.current_partition.extras["occa_backend"]
        return [
            f"--setup {self.case}",
            f"--backend {backend}",
            "--device-id 0",
        ]

    @property
    def nekrs_exec_cmd(self):
        return [f"{self.nekrs_binary}"]

    def setup_cmd(self, extra_args=[]):
        return lst2cmd([
            self.setup_case_path,
            self.current_system.name,
            self.nekrs_home,
            "--venv_path",
            self.venv_path_prefix,
            "--nodes",
            str(self.nn),
            "--model",
            str(self.model),
            *extra_args,
        ])

    def nekrs_cmd(self, extra_args=[]):
        return lst2cmd(
            self.mpiexec
            + self.nekrs_exec_cmd
            + self.nekrs_exec_opts
            + extra_args
        )

    def source_cmd(self):
        return lst2cmd([
            "source",
            os.path.join(self.venv_path, "bin", "activate"),
        ])

    @sanity_function
    def check_nekrs_exit_code(self):
        return sn.assert_found(
            r"finished with exit code 0",
            self.stdout,
            msg="NekRS finished with non-zero exit code.",
        )


class NekRSMLOfflineTest(NekRSMLTest):
    def __init__(self, **kwargs):
        kwargs["test_type"] = "offline"
        super().__init__(**kwargs)

    @property
    def gnn_output_dir(self):
        return os.path.join(self.stagedir, f"gnn_outputs_poly_{self.gnn_order}")

    @property
    def check_input_files_py(self):
        return os.path.join(self.gnn_dir, "check_input_files.py")

    @property
    def traj_root(self):
        return os.path.join(
            f"traj_poly_{self.gnn_order}", "tinit_0.000000_dtfactor_10"
        )

    @property
    def traj_dir(self):
        return os.path.join(self.stagedir, self.traj_root)

    def set_sr_gnn_target_and_input_list(self):
        tlist = f"{self.case}_p{self.sim_order * 10}*"
        ilist = f"{self.case}_p{self.gnn_order * 10}*"
        return lst2cmd([f"target_list=`ls {tlist}`; input_list=`ls {ilist}`"])

    def check_halo_info_cmd(self):
        return lst2cmd(
            self.mpiexec
            + [
                "python",
                os.path.join(self.gnn_dir, "create_halo_info_par.py"),
                "--POLY",
                str(self.gnn_order),
                "--PATH",
                self.gnn_output_dir,
            ]
        )

    def check_input_files_cmd(self):
        return lst2cmd([
            "python",
            self.check_input_files_py,
            "--REF",
            os.path.join(self.sourcesdir, "ref"),
            "--PATH",
            self.gnn_output_dir,
        ])

    def check_traj_cmd(self):
        cmds = []
        if self.time_dependency == "time_dependent":
            for rank in range(self.sim_ranks):
                suffix = f"data_rank_{rank}_size_{self.sim_ranks}"
                cmd = lst2cmd([
                    "python",
                    self.check_input_files_py,
                    "--REF",
                    os.path.join(
                        self.sourcesdir, "ref", self.traj_root, suffix
                    ),
                    "--PATH",
                    os.path.join(self.traj_dir, suffix),
                ])
                cmds.append(cmd)
        return cmds

    def generate_sr_gnn_data_cmd(self):
        return lst2cmd(
            self.mpiexec
            + [
                "python",
                os.path.join(self.gnn_dir, "nek_to_pt.py"),
                f"--case_path {self.stagedir}",
                "--target_snap_list ${target_list}",
                "--input_snap_list ${input_list}",
                f"--target_poly_order {self.sim_order}",
                f"--input_poly_order {self.gnn_order}",
                f"--n_element_neighbors {self.ml_args['n_element_neighbors']}",
            ]
        )

    def set_prerun_cmds(self):
        self.prerun_cmds += [
            self.setup_cmd(),
            self.source_cmd(),
            self.nekrs_cmd(extra_args=[f"--build-only {self.sim_ranks}"]),
            self.nekrs_cmd(),
        ]

        if self.model == "dist-gnn":
            self.prerun_cmds += [
                self.check_halo_info_cmd(),
                self.check_input_files_cmd(),
                *self.check_traj_cmd(),
            ]
        elif self.model == "sr-gnn":
            self.prerun_cmds += [
                self.set_sr_gnn_target_and_input_list(),
                self.generate_sr_gnn_data_cmd(),
            ]

    def set_executable_options(self):
        self.executable = lst2cmd([
            "python",
            os.path.join(self.gnn_dir, "main.py"),
        ])

        args = self.ml_args
        if args["model"] == "dist-gnn":
            self.executable_opts = [
                "halo_swap_mode=send_recv",
                "layer_norm=True",
                f"gnn_outputs_path={self.gnn_output_dir}",
                f"traj_data_path={self.traj_dir}",
                f"target_loss={args['target_loss']}",
                f"time_dependency={args['time_dependency']}",
            ]
            self.executable_opts += list(args.get("extra_opts", []))
        elif args["model"] == "sr-gnn":
            self.executable_opts = [
                f"epochs={args['epochs']}",
                f"n_element_neighbors={args['n_element_neighbors']}",
                f"n_messagePassing_layers={args['n_messagePassing_layers']}",
                f"data_dir={os.path.join(self.stagedir, 'pt_datasets')}",
                f"model_dir={os.path.join(self.stagedir, 'saved_models')}",
            ]

    def set_postrun_cmds(self):
        if self.model != "sr-gnn":
            return

        self.postrun_cmds += [
            "export model=${PWD}/`ls saved_models/*.tar`",
            lst2cmd(
                self.mpiexec
                + [
                    "python",
                    os.path.join(self.gnn_dir, "postprocess.py"),
                    "--model_path ${model}",
                    f"--case_path {self.stagedir}",
                    f"--output_name {self.case}",
                    f"--target_snap_list",
                    f"{self.case}_p{self.sim_order * 10}.f00000",
                    f"--input_snap_list",
                    f"{self.case}_p{self.gnn_order * 10}.f00000",
                    f"--target_poly_order {self.sim_order}",
                    f"--input_poly_order {self.gnn_order}",
                    f"--n_element_neighbors {self.ml_args['n_element_neighbors']}",
                ]
            ),
        ]

    @run_before("run")
    def setup_run(self):
        super().setup_run()
        self.set_prerun_cmds()
        self.set_executable_options()
        self.set_postrun_cmds()

    @sanity_function
    def check_run(self):
        nekrs_ok = self.check_nekrs_exit_code()

        pattern = (
            r"Total training time: \S+ seconds"
            if self.model == "sr-gnn"
            else r"SUCCESS! GNN training validated!"
        )
        gnn_ok = sn.assert_found(
            pattern,
            self.stdout,
            msg="GNN validation failed.",
        )

        inference_ok = (
            sn.assert_found(
                "Done with inference!",
                self.stdout,
                msg="GNN validation failed (inference).",
            )
            if self.model == "sr-gnn"
            else True
        )

        return nekrs_ok and gnn_ok and inference_ok


class NekRSMLOfflineRepartTest(NekRSMLOfflineTest):
    """Offline dist-gnn training on repartitioned nekRS output.

    nekRS runs at its own, fixed rank count (nekrs_ranks) and the
    repartition package (3rd_party/gnn/repartition) redistributes the
    graph and the training data written by the gnn plugin to the test's
    rank count before training. Running the test at different rpn values
    against the same target_loss checks that the loss is independent of
    the partitioning. See NekRSMLOfflineFldTest for the variant that
    reconstructs everything from a .f checkpoint alone.
    """

    def __init__(self, **kwargs):
        self.nekrs_ranks = kwargs.pop("nekrs_ranks", 2)
        self.repartition_method = kwargs.pop("repartition_method", "parrsb")
        super().__init__(**kwargs)

    @property
    def repart_graph_dir(self):
        return os.path.join(self.stagedir, "gnn_repartitioned")

    @property
    def repartition_pkg_root(self):
        return os.path.join(self.nekrs_home, "3rd_party", "gnn")

    def repartition_cli_opts(self):
        return [
            "--src-dir",
            self.gnn_output_dir,
            "--fld",
        ]

    def mpiexec_n(self, nranks, rpn):
        """Launcher prefix for a rank count independent of the test's."""
        cpu_bind_list = self.current_partition.extras["cpu_bind_list"]
        return self.job.launcher.command(self.job) + [
            f"-np {nranks}",
            f"-ppn {rpn}",
            f"--cpu-bind=list:{cpu_bind_list}",
            "--",
        ]

    def nekrs_cmd_n(self, nranks, rpn, extra_args=[]):
        return lst2cmd(
            self.mpiexec_n(nranks, rpn)
            + self.nekrs_exec_cmd
            + self.nekrs_exec_opts
            + extra_args
        )

    def repartition_cmd(self):
        return lst2cmd(
            self.mpiexec
            + [
                "python",
                "-m",
                "repartition.cli",
                "--out-dir",
                self.repart_graph_dir,
                "--method",
                self.repartition_method,
            ]
            + self.repartition_cli_opts()
        )

    def parrsb_shim_cmds(self):
        """Build the parRSB ctypes shim into the stage dir.

        The shim source and build script are installed with the
        repartition package; libparRSB.a/libgs.a come from NEKRS_HOME.
        Building into the stage dir keeps the (possibly shared,
        read-only) install tree untouched; PARRSB_SHIM_LIB makes
        repartition.parrsb pick the result up.
        """
        script = os.path.join(
            self.repartition_pkg_root, "repartition", "build_parrsb_shim.sh"
        )
        lib = os.path.join(self.stagedir, "libparrsb_shim.so")
        return [
            lst2cmd([
                f"NEKRS_HOME={self.nekrs_home}",
                "bash",
                script,
                self.stagedir,
            ]),
            f"export PARRSB_SHIM_LIB={lib}",
        ]

    def set_prerun_cmds(self):
        nekrs_rpn = min(
            self.nekrs_ranks,
            self.current_partition.extras["ranks_per_node"],
        )
        self.prerun_cmds += [
            self.setup_cmd(),
            self.source_cmd(),
            f"export PYTHONPATH={self.repartition_pkg_root}:$PYTHONPATH",
            # Both routes out of this class reach ADIOS2: the .bp subclasses
            # hand graph.bp straight to the trainer's AdiosSource, and
            # repartition.cli imports adios2 to convert it. Neither the
            # frameworks module nor the venv puts the bindings on the path.
            *self.adios2_pythonpath_cmds(),
        ]
        if self.repartition_method == "parrsb":
            self.prerun_cmds += self.parrsb_shim_cmds()
        self.prerun_cmds += [
            self.nekrs_cmd_n(
                self.nekrs_ranks,
                nekrs_rpn,
                extra_args=[f"--build-only {self.nekrs_ranks}"],
            ),
            self.nekrs_cmd_n(self.nekrs_ranks, nekrs_rpn),
            self.repartition_cmd(),
        ]

    def set_executable_options(self):
        self.executable = lst2cmd([
            "python",
            os.path.join(self.gnn_dir, "main.py"),
        ])

        args = self.ml_args
        self.executable_opts = [
            "halo_swap_mode=send_recv",
            "layer_norm=True",
            f"gnn_outputs_path={self.repart_graph_dir}",
            f"target_loss={args['target_loss']}",
            f"time_dependency={args['time_dependency']}",
        ]
        self.executable_opts += list(args.get("extra_opts", []))


class NekRSMLOfflineFldTest(NekRSMLOfflineRepartTest):
    """Offline dist-gnn training through .f checkpoint files only.

    nekRS writes a single .f checkpoint at its own, fixed rank count
    (nekrs_ranks) and produces no gnn_outputs or trajectory files; the
    repartition package reconstructs the graph (coordinate coincidence
    with periodic folding) and the training data from that file at the
    test's rank count. Running the test at different rpn values against
    the same target_loss checks that the loss is independent of both the
    reconstruction and the partitioning.
    """

    def __init__(self, **kwargs):
        self.periodic = kwargs.pop("periodic", "xyz")
        super().__init__(**kwargs)

    @property
    def repart_graph_dir(self):
        return os.path.join(self.stagedir, "gnn_from_fld")

    def repartition_cli_opts(self):
        return [
            "--fld-mesh",
            f"{self.case}0.f00000",
            "--periodic",
            self.periodic,
        ]


class NekRSMLOfflineTrajBpTest(NekRSMLOfflineRepartTest):
    """Offline dist-gnn trajectory training straight from ADIOS2 BP5.

    nekRS runs at its own, fixed rank count (nekrs_ranks) and writes the
    graph to graph.bp and the trajectory to a multi-step trainingData.bp
    (one ADIOS step per snapshot) instead of the one-file-per-rank
    binaries used by NekRSMLOfflineTest. The trainer is handed those two
    .bp paths directly: it selects AdiosSource on the .bp suffix,
    repartitions the graph onto the test's rank count in memory and
    builds the trajectory pairs by walking the ADIOS steps, so there is
    no repartition.cli pre-pass and no intermediate .bin tree.

    Running the test at rpn == nekrs_ranks and rpn != nekrs_ranks against
    the same target_loss checks that the loss is independent of the
    partitioning. See NekRSMLOfflineTrajBpCliTest for the variant that
    goes through repartition.cli instead.
    """

    @property
    def graph_bp(self):
        return os.path.join(self.stagedir, "graph.bp")

    @property
    def train_bp(self):
        return os.path.join(self.stagedir, "trainingData.bp")

    def set_prerun_cmds(self):
        """The base prerun without its trailing repartition_cmd().

        This flavour has nothing to convert -- the trainer reads the two
        .bp files itself -- but everything before that step (setup,
        PYTHONPATH, the parRSB shim, the nekRS build and run) is still
        needed, so take the base list and drop its last entry rather than
        restating it here.
        """
        before = len(self.prerun_cmds)
        super().set_prerun_cmds()
        assert len(self.prerun_cmds) > before, "base added no commands"
        # Match on the module name, not on the regenerated command string:
        # the check should survive a change in how mpiexec is spelled and
        # only fire if the base stops ending with the conversion step.
        assert "repartition.cli" in self.prerun_cmds[-1], (
            "expected NekRSMLOfflineRepartTest.set_prerun_cmds to end with "
            f"the repartition step, found: {self.prerun_cmds[-1]}"
        )
        del self.prerun_cmds[-1]

    @property
    def repart_graph_dir(self):
        # The base passes this as gnn_outputs_path; handing it the .bp
        # file is what selects the trainer's ADIOS2 path.
        return self.graph_bp

    def set_executable_options(self):
        super().set_executable_options()
        self.executable_opts.append(f"traj_data_path={self.train_bp}")


class NekRSMLOfflineTrajBpCliTest(NekRSMLOfflineTrajBpTest):
    """The same BP5 trajectory case, materialized by repartition.cli.

    Converts graph.bp and trainingData.bp into a POSIX gnn_outputs tree
    at the test's rank count and trains from that, exercising the CLI
    reader and the .bin trainer path. It shares nekRS's side and its
    target_loss with NekRSMLOfflineTrajBpTest, so running both checks
    that the in-memory and materialized routes agree.
    """

    @property
    def repart_graph_dir(self):
        return os.path.join(self.stagedir, "gnn_from_bp")

    @property
    def repart_traj_dir(self):
        return os.path.join(self.stagedir, "traj_from_bp")

    def repartition_cli_opts(self):
        return [
            "--graph-bp",
            self.graph_bp,
            "--train-bp",
            self.train_bp,
            "--train-bp-mode",
            "traj",
            "--traj-out",
            self.repart_traj_dir,
        ]

    def set_prerun_cmds(self):
        # Restore the repartition step the in-memory parent removes.
        NekRSMLOfflineRepartTest.set_prerun_cmds(self)

    def set_executable_options(self):
        NekRSMLOfflineRepartTest.set_executable_options(self)
        self.executable_opts.append(f"traj_data_path={self.repart_traj_dir}")


class NekRSMLOnlineTest(NekRSMLTest):
    def __init__(self, **kwargs):
        kwargs["test_type"] = "online"
        super().__init__(**kwargs)

    @property
    def experiment_name(self):
        return f"NekRS-ML-{self.case}"

    @property
    def driver(self):
        return os.path.join(self.stagedir, self.client_prefix + "driver.py")

    @property
    def config_yaml(self):
        return os.path.join(self.stagedir, self.client_prefix + "config.yaml")

    def setup_torch_env_vars(self):
        return [
            "export TORCH_PATH=$( python -c 'import torch; print(torch.__path__[0])' )",
            "export LD_LIBRARY_PATH=$TORCH_PATH/lib:$LD_LIBRARY_PATH",
            "export SR_SOCKET_TIMEOUT=10000",
        ]

    def create_traj_config(self):
        with open(f"{self.config_yaml}.reframe", "w") as f:
            if self.client == "smartredis":
                f.write("###################\n")
                f.write("# Database config #\n")
                f.write("###################\n")
                f.write("database:\n")
                f.write("    launch: True\n")
                f.write('    backend: "redis"\n')
                f.write(f'    deployment: "{self.deployment}"\n')
                f.write(f'    exp_name: "{self.experiment_name}"\n')
                # FIXME: The following should be machine-dependent:
                f.write("    port: 6782\n")
                f.write('    network_interface: "uds"\n')
                f.write('    launcher: "pals"\n')
            elif self.client == "adios":
                f.write("###################\n")
                f.write("# Workflow config #\n")
                f.write("###################\n")
                f.write(
                    f"scheduler: {self.current_partition.scheduler.registered_name}\n"
                )
                f.write(f'deployment: "{self.deployment}"\n')
            f.write("\n")

            f.write("##############\n")
            f.write("# Run config #\n")
            f.write("##############\n")
            f.write("run_args:\n")
            f.write(f"    nodes: {self.nn}\n")
            f.write(f"    sim_nodes: {self.sim_nn}\n")
            f.write(f"    simprocs: {self.sim_ranks}\n")
            f.write(f"    simprocs_pn: {self.sim_rpn}\n")
            f.write(f'    sim_cpu_bind: "list:{":".join(self.sim_cpu_ids)}"\n')
            f.write(f"    ml_nodes: {self.ml_nn}\n")
            f.write(f"    mlprocs: {self.ml_ranks}\n")
            f.write(f"    mlprocs_pn: {self.ml_rpn}\n")
            f.write(f'    ml_cpu_bind: "list:{":".join(self.ml_cpu_ids)}"\n')
            if self.client == "smartredis":
                f.write(f"    db_nodes: {self.db_nn}\n")
                f.write(f"    dbprocs_pn: {self.db_rpn}\n")
                f.write(f"    db_cpu_bind: [{self.db_cpu_ids}]\n")
            f.write("\n")

            f.write("#####################\n")
            f.write("# Simulation config #\n")
            f.write("#####################\n")
            f.write("sim:\n")
            f.write(f'    executable: "{self.nekrs_binary}"\n')
            f.write(f'    arguments: "{lst2cmd(self.nekrs_exec_opts)}"\n')
            f.write(f'    affinity: ""\n')
            if self.client == "smartredis":
                f.write(
                    f'    copy_files: ["./{self.case}.usr","./{self.case}.par","./{self.case}.udf","./{self.case}.re2"]\n'
                )
                f.write('    link_files: [".cache"]\n')
            f.write("\n")

            f.write("##################\n")
            f.write("# Trainer config #\n")
            f.write("##################\n")
            f.write("train:\n")
            f.write(
                f'    executable: "{os.path.join(self.gnn_dir, "main.py")}"\n'
            )
            f.write('    affinity: ""\n')

            arg_str = (
                "    arguments: "
                '"halo_swap_mode=send_recv layer_norm=True online=True verbose=True '
                f"consistency=True target_loss={self.target_loss} "
                f"device_skip={self.sim_rpn} time_dependency={self.time_dependency} "
            )
            extra_opts = self.ml_args.get("extra_opts", [])
            if extra_opts:
                arg_str += " ".join(extra_opts) + " "
            if self.client == "smartredis":
                arg_str += f'client.db_nodes={self.db_nn}" '
            elif self.client == "adios":
                arg_str += (
                    f"client.backend=adios client.adios_transport={self.current_partition.extras['adios_transport']} "
                    'online_update_freq=500 hidden_channels=32 n_mlp_hidden_layers=5 n_messagePassing_layers=4" '
                )
            f.write(arg_str + "\n")

            if self.client == "smartredis":
                f.write("    copy_files: []\n")
                f.write("    link_files: []\n")

    def set_prerun_cmds(self):
        self.prerun_cmds += [
            self.setup_cmd(
                extra_args=[
                    f"--client {self.client}",
                    f"--deployment {self.deployment}",
                ]
            ),
            self.source_cmd(),
            *self.setup_torch_env_vars(),
            *self.adios2_pythonpath_cmds(),
            "export OMP_PROC_BIND=spread",
            "export OMP_PLACES=threads",
            lst2cmd([
                "cp",
                f"{self.config_yaml}.reframe",
                self.config_yaml,
            ]),
            self.nekrs_cmd(extra_args=[f"--build-only {self.sim_ranks}"]),
        ]

    def set_executable_options(self):
        self.executable_opts = []
        self.executable = lst2cmd(["python", self.driver])

    @run_before("run")
    def setup_run(self):
        super().setup_run()
        self.create_traj_config()
        self.set_prerun_cmds()
        self.set_launcher_options(nn=1, rpn=1)
        self.set_executable_options()

    @sanity_function
    def check_run(self):
        nekrs_ok = self.check_nekrs_exit_code()

        if self.client == "smartredis":
            train_out = os.path.join(
                self.stagedir, self.experiment_name, "train", "train.out"
            )
        else:
            train_out = os.path.join(self.stagedir, "logs", "train_0.out")

        train_out_present = sn.assert_true(
            os.path.isfile(train_out),
            f"train.out could not be found in path {train_out}",
        )

        gnn_ok = sn.assert_found(
            r"SUCCESS! GNN training validated!",
            train_out,
            msg="GNN validation failed.",
        )

        return nekrs_ok and train_out_present and gnn_ok


class EnsembleTest(NekRSMLTest):
    """nekRS ensemble launched via EnsembleLauncher (el CLI).

    Required kwargs (in addition to ``case`` / ``directory`` / ``rpn``):
        members           Number of ensemble members.
        nodes_per_member  Nodes assigned to each member by EL.
        gen_args          Extra args passed to gen_ensemble_inputs.py
                          (e.g. ['--hillScale', '0.8,1.2,4']).
    """

    def __init__(self, **args):
        for arg in ["case", "directory", "rpn", "members", "nodes_per_member"]:
            if arg not in args:
                raise KeyError(f"Required kwarg {arg} was not found.")

        members = args.pop("members")
        nodes_per_member = args.pop("nodes_per_member")
        gen_args = args.pop("gen_args", [])

        # EnsembleTest is one ReFrame job spanning all members.
        args["nn"] = members * nodes_per_member
        # NekRSMLTest requires these; values are irrelevant for ensembles
        # but feed into the tag set and arg validation.
        args.setdefault("test_type", "ensemble")
        args.setdefault("time_dependency", "ensemble")

        super().__init__(**args)

        self._members = members
        self._nodes_per_member = nodes_per_member
        self._gen_args = list(gen_args)

        self.descr = f"NekRS-ML ensemble test ({members} members)"
        self.tags |= {"ensemble", "el"}

    @property
    def ensemble_run_dir(self):
        return os.path.join(self.stagedir, "run_dir")

    @property
    def cpu_bind_list_el(self):
        # EL config wants commas, mpiexec --cpu-bind=list:... wants colons.
        return self.current_partition.extras["cpu_bind_list"].replace(":", ",")

    @property
    def venv_path(self):
        return f"{self.venv_path_prefix}_{self.client}_el"

    def setup_cmd(self, extra_args=[]):
        # No model by default
        return lst2cmd([
            self.setup_case_path,
            self.current_system.name,
            self.nekrs_home,
            "--venv_path",
            self.venv_path_prefix,
            "--nodes",
            str(self.nn),
            *extra_args,
        ])

    def set_prerun_cmds(self):
        backend = self.current_partition.extras["occa_backend"]
        build_only_ranks = self._nodes_per_member * self.rpn
        self.prerun_cmds += [
            self.setup_cmd(extra_args=["--ensemble", "el"]),
            self.source_cmd(),
            self.nekrs_cmd(extra_args=[f"--build-only {build_only_ranks}"]),
            lst2cmd([
                "python",
                "gen_ensemble_inputs.py",
                self.case,
                "--ppn",
                str(self.rpn),
                "--cpu-bind",
                f'"{self.cpu_bind_list_el}"',
                "--backend",
                backend,
                "--system",
                self.system,
                *self._gen_args,
            ]),
        ]

    def set_executable_options(self):
        self.executable = "el"
        self.executable_opts = [
            "start",
            os.path.join(self.ensemble_run_dir, "config.json"),
            "--system-config-file",
            os.path.join(self.ensemble_run_dir, "system_config.json"),
            "--launcher-config-file",
            os.path.join(self.ensemble_run_dir, "launcher_config.json"),
        ]

    def set_postrun_cmds(self):
        # Summarise per-member outcomes so sanity can inspect self.stdout.
        self.postrun_cmds += [
            "n_members=$(ls -d run_dir/*/ 2>/dev/null | wc -l)",
            'n_ok=$(grep -l "finished with exit code 0" '
            "run_dir/*/nekrs.out 2>/dev/null | wc -l)",
            'echo "ENSEMBLE_SUMMARY n_members=$n_members n_ok=$n_ok"',
        ]

    @run_before("run")
    def setup_run(self):
        super().setup_run()
        # Use a one-member launcher footprint for the shared `--build-only`
        # call captured by `set_prerun_cmds` (nekrs_cmd reads launcher.options
        # at the time it is called and bakes them into a plain string).
        self.set_launcher_options(nn=self._nodes_per_member, rpn=self.rpn)
        self.set_prerun_cmds()
        self.set_executable_options()
        self.set_postrun_cmds()
        # `el start` must run as a single head-node process WITHOUT mpiexec
        # (EnsembleLauncher spawns its own mpiexec for each member from the
        # JSON config). Swap the job's launcher to the local one *after* the
        # prerun mpiexec strings have already been baked in above.
        from reframe.core.backends import getlauncher

        self.job.launcher = getlauncher("local")()

    @sanity_function
    def check_run(self):
        n_members = sn.extractsingle(
            r"ENSEMBLE_SUMMARY n_members=(\d+) n_ok=\d+",
            self.stdout,
            1,
            int,
        )
        n_ok = sn.extractsingle(
            r"ENSEMBLE_SUMMARY n_members=\d+ n_ok=(\d+)",
            self.stdout,
            1,
            int,
        )
        return sn.all([
            sn.assert_eq(
                n_members,
                self._members,
                msg=f"expected {self._members} member dirs, got {{0}}",
            ),
            sn.assert_eq(
                n_ok,
                self._members,
                msg=f"only {{0}} of {self._members} members finished cleanly",
            ),
        ])


class DistDGNOfflineFldTest(NekRSMLOfflineRepartTest):
    """End-to-end Dist-DGN pipeline of examples/ext_cyl_dgn, shortened.

    nekRS runs for num_steps steps at its own, fixed rank count
    (nekrs_ranks): the gnn plugin writes the graph and the
    boundary-condition data to gnn_outputs_poly_<N>, and the UDF writes a
    .f checkpoint every snapshot_interval steps -- the training snapshots,
    listed by <case>.nek5000. The trainer then reads the graph natively
    when the test runs at nekrs_ranks, or repartitions it in memory
    otherwise, reads the velocity straight from the .f files by global
    element id, and trains a small model for a few steps against
    target_loss. Running at several rpn values with one target_loss checks
    that the loss does not depend on the partition. Finally inference, at
    the test's rank count, writes one sample as a Nek5000 field file plus
    its .nek5000 metafile.
    """

    def __init__(self, **kwargs):
        kwargs.setdefault("model", "dist-dgn")
        self.num_steps = kwargs.pop("num_steps", 40)
        self.snapshot_interval = kwargs.pop("snapshot_interval", 4)
        self.train_steps = kwargs.pop("train_steps", 4)
        super().__init__(**kwargs)

    @property
    def nek5000_file(self):
        return os.path.join(self.stagedir, f"{self.case}.nek5000")

    @property
    def nek_samples_dir(self):
        return os.path.join(self.stagedir, "nek_samples")

    def shorten_run_cmd(self):
        """Run num_steps steps and snapshot from the start (the example
        runs 15000 steps and snapshots only the developed wake)."""
        return lst2cmd([
            "sed -i",
            f"-e 's/^numSteps *=.*/numSteps = {self.num_steps}/'",
            "-e 's/^snapshotStart *=.*/snapshotStart = 0/'",
            f"-e 's/^snapshotInterval *=.*/snapshotInterval = {self.snapshot_interval}/'",
            f"{self.case}.par",
        ])

    def halo_info_cmd(self, nranks, rpn):
        """Halo files for the native route (training at nekrs_ranks)."""
        return lst2cmd(
            self.mpiexec_n(nranks, rpn)
            + [
                "python",
                os.path.join(self.gnn_dir, "create_halo_info_par.py"),
                "--POLY",
                str(self.gnn_order),
                "--PATH",
                self.gnn_output_dir,
            ]
        )

    def set_prerun_cmds(self):
        nekrs_rpn = min(
            self.nekrs_ranks,
            self.current_partition.extras["ranks_per_node"],
        )
        self.prerun_cmds += [self.setup_cmd(), self.source_cmd()]
        if self.repartition_method == "parrsb":
            self.prerun_cmds += self.parrsb_shim_cmds()
        self.prerun_cmds += [
            self.shorten_run_cmd(),
            self.nekrs_cmd_n(
                self.nekrs_ranks,
                nekrs_rpn,
                extra_args=[f"--build-only {self.nekrs_ranks}"],
            ),
            self.nekrs_cmd_n(self.nekrs_ranks, nekrs_rpn),
            self.halo_info_cmd(self.nekrs_ranks, nekrs_rpn),
        ]

    def model_opts(self):
        """Shared by training and inference: inference rebuilds the same
        (small) architecture to load the trained weights."""
        return [
            "model_name=graph_transformer",
            "hierarchical_attention=True",
            "k_summary=4",
            "n_transformer_layers=2",
            "mlp_hidden_channels=32",
            "readout_mixed_precision=True",
            "input_node_features=2",
            "cond_node_features=True",
            "plugin_bcs=true",
            f"repartition_method={self.repartition_method}",
            f"gnn_outputs_path={self.gnn_output_dir}",
            f"train_data_path={self.nek5000_file}",
            f"model_dir={os.path.join(self.stagedir, 'saved_models')}",
        ]

    def set_executable_options(self):
        self.executable = lst2cmd([
            "python",
            os.path.join(self.gnn_dir, "main.py"),
        ])
        self.executable_opts = self.model_opts() + [
            "batch_size=2",
            f"phase1_steps={self.train_steps}",
            "phase2_steps=0",
            f"target_loss={self.target_loss}",
        ]

    def set_postrun_cmds(self):
        self.postrun_cmds += [
            lst2cmd(
                self.mpiexec
                + [
                    "python",
                    os.path.join(self.gnn_dir, "inference.py"),
                    "model_task=inference",
                    *self.model_opts(),
                    "num_gen_samples=1",
                    "nek_output=True",
                    f"nek_output_path={self.nek_samples_dir}",
                ]
            ),
        ]

    @sanity_function
    def check_run(self):
        return sn.all([
            self.check_nekrs_exit_code(),
            sn.assert_found(
                r"SUCCESS! GNN training validated!",
                self.stdout,
                msg="Dist-DGN training failed validation.",
            ),
            sn.assert_found(
                r"Wrote \S+/nek_samples/dgn\.nek5000 \(1 samples\)",
                self.stdout,
                msg="Dist-DGN inference wrote no Nek5000 sample.",
            ),
        ])


class DistDGNUnitTest(RunOnlyTest):
    """Run the dist-dgn pytest suite (``3rd_party/gnn/dist-dgn/tests``)
    against the installed nekRS tree on a single compute node.

    The suite runs on CPU and needs no case data. It covers graph
    symmetrization and edge displacements, periodic RoPE, the Dirichlet
    constraint helpers, the hierarchical attention modules, rank invariance,
    and the I/O around the model: Nek5000 field-file writing, repartitioned
    plugin outputs, and .f training data routed by global element id. The
    MPI cases (mpiexec on the allocated node) and the pymech cross-checks
    run as part of it.
    """

    nekrs_build = fixture(NekRSBuild, scope="environment")

    def __init__(self):
        super().__init__(1, 1)
        self.descr = "dist-dgn unit tests (pytest)"
        self.maintainers = ["riccardo.balin@gmail.com"]
        self.tags = {"all", "unit", "dist-dgn", "dist_dgn_unit"}
        # pip install plus a few seconds of tests; keep the PBS request short.
        self.walltime = "00:20:00"

    @property
    def venv_path(self):
        return os.path.join(self.stagedir, "_env_dist-dgn_unit")

    @property
    def tests_dir(self):
        return os.path.join(
            self.nekrs_home, "3rd_party", "gnn", "dist-dgn", "tests"
        )

    @run_after("setup")
    def set_paths_exec(self):
        self.nekrs_home = os.path.realpath(self.nekrs_build.install_path)
        self.sourcesdir = None

    @run_before("run")
    def setup_run(self):
        # Same venv recipe as `setup_case --model dist-dgn`: system site
        # packages (torch, mpi4py from the frameworks module) plus the
        # pure-Python extras. pip skips anything already provided.
        self.prerun_cmds += [
            f"python -m venv --system-site-packages {self.venv_path}",
            f"source {self.venv_path}/bin/activate",
            "pip install -q torch_geometric hydra-core pytest einops pymech",
        ]
        self.env_vars |= {
            # Keep the install tree clean: no __pycache__ or .pytest_cache.
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        self.executable = lst2cmd([
            "python",
            "-m",
            "pytest",
            "-v",
            "-p",
            "no:cacheprovider",
            self.tests_dir,
        ])
        # pytest is a single process; run it directly on the compute node.
        from reframe.core.backends import getlauncher

        self.job.launcher = getlauncher("local")()

    @sanity_function
    def check_pytest(self):
        return sn.all([
            sn.assert_found(r"=+ \d+ passed", self.stdout),
            sn.assert_not_found(
                r"=+ .*\d+ (failed|error)", self.stdout,
                msg="dist-dgn unit tests reported failures or errors",
            ),
        ])
