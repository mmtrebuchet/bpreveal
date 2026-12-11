#!/usr/bin/env python3
"""Tests for ``bpreveal.tools.slurm``, which writes SLURM job scripts and a DAG submit script.

Made with an AI tool (Claude Code), 2026-11-12. Edited with Claude Code (claude-opus-5-5),
2026-12-11: test_missing_directories_are_reported covers the slurm/ and logs/ checks in the
script writers.

These tests GENERATE scripts (into a temporary directory) and inspect their text. Nothing is
ever submitted: no sbatch/srun/squeue is called. A shell is started in two places, both with
an empty ``PATH``, so not even a mistaken execution could find ``sbatch``. ``zsh -n`` only
parses a whole script (``-n`` = NO_EXEC). ``zsh -f -c`` runs just the array-task dispatch
part of a script (no header, no rc files), whose tasks are subshells like ``(exit 3)``.

What is checked, all against hand-worked expectations: the #SBATCH header fields; array
headers and the task-id -> command mapping; that an array task's exit status is its
command's (Slurm's ``afterok`` relies on it); GPU type selection; the local runner's ``sem``
parallelism (``min(cpus // ntasks, memory // mem)``); and, for writeDependencyScript, that a
scrambled job list is submitted in dependency order with each job's ``afterok`` list naming
exactly its dependencies' job ids (and the optional base job id), plus the cancel script and
the local (non-SLURM) variant. Execute permission is checked where the 5.3.0 changelog
promises it (local scripts and the dependency script).

Gotcha (not a bug, but easy to trip over): the functions do not create
``<workDir>/slurm`` or ``<workDir>/logs``; the tests create them. jobsNonGpu, jobsGpu and
writeDependencyScript need both, jobsLocal needs only ``slurm``, and the config functions
don't check.

Run with::

    python -m unittest -v tools.test_slurm   # from test/unit
    python -m unittest discover -s test/unit # whole suite, from repo root
"""
import os
import re
import shutil
import stat
import subprocess
import tempfile
import unittest

from bpreveal import logUtils
from bpreveal.tools import slurm

import suiteSetup

_ENV = "bpreveal-test-env"


def _isExecutable(fname: str) -> bool:
    """Whether the owner-execute bit is set."""
    return bool(os.stat(fname).st_mode & stat.S_IXUSR)


def _read(fname: str) -> str:
    """Return a file's text."""
    with open(fname, "r") as fp:
        return fp.read()


def _arrayBlocks(script: str) -> dict[int, str]:
    """Map each ``if``/``elif [[ ${SLURM_ARRAY_TASK_ID} == i ]]`` branch's i to its command."""
    pat = re.compile(r"(?:el)?if \[\[ \$\{SLURM_ARRAY_TASK_ID\} == (\d+) \]\] ; then\n    (.*)\n")
    return {int(m.group(1)): m.group(2) for m in pat.finditer(script)}


class TestSlurmScripts(unittest.TestCase):
    """Script generation into a scratch working directory."""

    def setUp(self) -> None:
        self.workDir = tempfile.mkdtemp()
        os.mkdir(os.path.join(self.workDir, "slurm"))
        os.mkdir(os.path.join(self.workDir, "logs"))
        self.cfg = slurm.configSlurm(["~/.zshrc", "~/.bpreveal_rc"], _ENV, self.workDir,
                                     maxJobs=7, modules=("bedtools", "meme"))

    def tearDown(self) -> None:
        shutil.rmtree(self.workDir)

    def _assertParses(self, fname: str) -> None:
        """``zsh -n`` (parse only, nothing is executed) accepts the script."""
        zsh = shutil.which("zsh")
        if zsh is None:
            self.skipTest("zsh is not installed")
        proc = subprocess.run([zsh, "-n", fname], capture_output=True, text=True,
                              env={"PATH": ""}, timeout=30, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_config_dicts(self) -> None:
        """rc files become source lines, modules become ml lines, env name -> conda lines."""
        self.assertEqual(self.cfg["sourceShell"], "source ~/.zshrc\nsource ~/.bpreveal_rc\n")
        self.assertEqual(self.cfg["moduleString"], "ml bedtools\nml meme")
        self.assertEqual(self.cfg["condaString"], f"conda deactivate\nconda activate {_ENV}\n")
        self.assertEqual((self.cfg["maxJobs"], self.cfg["gpuType"], self.cfg["workDir"]),
                         (7, "any", self.workDir))
        for rc in ("~/.zshrc", ["~/.zshrc"]):
            self.assertEqual(slurm.configSlurm(rc, _ENV, self.workDir)["sourceShell"],
                             "source ~/.zshrc\n")
        self.assertEqual(slurm.configSlurm("~/.zshrc", _ENV, self.workDir)["moduleString"],
                         "\n".join(f"ml {m}" for m in slurm.DEFAULT_MODULES))
        with self.assertRaises(AssertionError):  # the cerebro "ml" module is not supported
            slurm.configSlurm("~/.zshrc", "ml", self.workDir)
        local = slurm.configSlurmLocal("~/.zshrc", _ENV, self.workDir, cpus=32, memory=64)
        self.assertEqual((local["cpus"], local["memory"]), (32, 64))
        self.assertEqual(local["sourceShell"], "source ~/.zshrc\n")

    def test_any_number_of_rc_files_is_sourced(self) -> None:
        """Three rc files give three source lines, in order; none gives none."""
        rcFiles = ["/etc/zshrc", "~/.zshrc", "~/.bpreveal_rc"]
        expected = "source /etc/zshrc\nsource ~/.zshrc\nsource ~/.bpreveal_rc\n"
        self.assertEqual(slurm.configSlurm(rcFiles, _ENV, self.workDir)["sourceShell"],
                         expected)
        local = slurm.configSlurmLocal(rcFiles, _ENV, self.workDir, cpus=4, memory=8)
        self.assertEqual(local["sourceShell"], expected)
        self.assertEqual(slurm.configSlurm([], _ENV, self.workDir)["sourceShell"], "")

    def test_single_cpu_job(self) -> None:
        """One task: plain (non-array) header with the requested resources."""
        fname = slurm.jobsNonGpu(self.cfg, ["echo hello"], "prep", 4, 16, "01:30:00",
                                 extraHeader="export FOO=1")
        self.assertEqual(fname, os.path.join(self.workDir, "slurm", "prep.slurm"))
        text = _read(fname)
        self.assertTrue(text.startswith("#!/usr/bin/env zsh\n"))
        for line in ("#SBATCH --job-name prep", "#SBATCH --ntasks=1",
                     "#SBATCH --cpus-per-task=4", "#SBATCH --nodes=1", "#SBATCH --mem=16gb",
                     "#SBATCH --time=01:30:00", "#SBATCH --partition=compute",
                     f"#SBATCH --output={self.workDir}/logs/prep_%j.out",
                     "source ~/.zshrc", "ml meme", f"conda activate {_ENV}", "export FOO=1",
                     "echo hello"):
            self.assertIn(line + "\n", text)
        self.assertNotIn("--array", text)
        self.assertNotIn("SLURM_ARRAY_TASK_ID", text)
        # Setup comes before the work: modules and conda, then the extra header, then the task.
        order = [text.index(s) for s in ("ml bedtools", "conda activate", "export FOO=1",
                                         "echo hello")]
        self.assertEqual(order, sorted(order))
        self._assertParses(fname)

    def test_array_cpu_job_maps_task_ids_to_commands(self) -> None:
        """Several tasks: an array 1-N%maxJobs, task i runs the i-th command."""
        tasks = [f"prepareTrainingData config_{i}.json" for i in range(5)]
        text = _read(slurm.jobsNonGpu(self.cfg, tasks, "prepAll", 2, 8, "00:10:00"))
        self.assertIn("#SBATCH --array=1-5%7\n", text)
        self.assertIn(f"#SBATCH --output={self.workDir}/logs/prepAll_%A_%a.out\n", text)
        self.assertEqual(_arrayBlocks(text), {i + 1: t for i, t in enumerate(tasks)})

    def test_gpu_jobs(self) -> None:
        """GPU partition; 'any' GPU gives --gres gpu:1, a named type gives gpu:<type>:1."""
        fname = slurm.jobsGpu(self.cfg, ["trainSoloModel solo.json"], "train", 8, 60,
                              "12:00:00")
        text = _read(fname)
        for line in ("#SBATCH --partition=gpu", "#SBATCH --gres gpu:1", "#SBATCH --mem=60gb",
                     "#SBATCH --cpus-per-task=8", "trainSoloModel solo.json"):
            self.assertIn(line + "\n", text)
        self._assertParses(fname)
        self.cfg["gpuType"] = "a100"
        tasks = ["interpretPisa a.json", "interpretPisa b.json"]
        text = _read(slurm.jobsGpu(self.cfg, tasks, "pisa", 8, 60, "12:00:00"))
        self.assertIn("#SBATCH --gres gpu:a100:1\n", text)
        self.assertIn("#SBATCH --array=1-2%7\n", text)
        self.assertEqual(_arrayBlocks(text), {1: tasks[0], 2: tasks[1]})

    def test_array_task_exit_status_is_its_commands(self) -> None:
        """Task i's script exits with task i's status; an id with no task exits non-zero.

        Slurm's ``afterok`` trusts the batch script's exit status, so a failed array task
        must not exit 0. Tasks 1 and 3 fail with distinct statuses (3 and 5), task 2
        succeeds. Only the dispatch part of the script is run, from its first
        ``SLURM_ARRAY_TASK_ID`` test to the end.
        """
        zsh = shutil.which("zsh")
        if zsh is None:
            self.skipTest("zsh is not installed")
        tasks = ["(exit 3)", "true", "(exit 5)"]
        expected = {"1": 3, "2": 0, "3": 5, "4": 1, "0": 1}
        for func in (slurm.jobsNonGpu, slurm.jobsGpu):
            text = _read(func(self.cfg, tasks, "status", 1, 1, "00:01:00"))
            dispatch = text[text.index("if [[ ${SLURM_ARRAY_TASK_ID}"):]
            for taskId, status in expected.items():
                with self.subTest(func=func.__name__, taskId=taskId):
                    proc = subprocess.run([zsh, "-f", "-c", dispatch], capture_output=True,
                                          text=True, timeout=30, check=False,
                                          env={"PATH": "", "SLURM_ARRAY_TASK_ID": taskId})
                    self.assertEqual(proc.returncode, status, proc.stderr)
                    if taskId in ("4", "0"):
                        self.assertIn(f"No task for SLURM_ARRAY_TASK_ID={taskId}",
                                      proc.stderr)

    def test_local_scripts(self) -> None:
        """jobsLocal: an executable zsh script; parallel mode throttles with sem."""
        local = slurm.configSlurmLocal("~/.zshrc", _ENV, self.workDir, cpus=32, memory=64)
        tasks = ["makePredictions a.json", "makePredictions b.json", "makePredictions c.json"]
        fname = slurm.jobsLocal(local, tasks, "predict")
        self.assertEqual(fname, os.path.join(self.workDir, "slurm", "predict.zsh"))
        self.assertTrue(_isExecutable(fname))
        text = _read(fname)
        self.assertNotIn("#SBATCH", text)
        positions = [text.index(t + "\n") for t in tasks]
        self.assertEqual(positions, sorted(positions))
        self.assertGreater(positions[0], text.index(f"conda activate {_ENV}"))
        self._assertParses(fname)
        # 4 cores and 32 GB per job: min(32 // 4, 64 // 32) = 2 jobs at once.
        text = _read(slurm.jobsLocal(local, tasks, "predictPar", ntasks=4, mem=32,
                                     parallel=True))
        self.assertEqual([line for line in text.splitlines() if line.startswith("sem")],
                         [f"sem -j 2 {t}" for t in tasks] + ["sem --wait"])
        # A job bigger than the machine still runs, one at a time.
        text = _read(slurm.jobsLocal(local, tasks, "predictBig", ntasks=64, mem=128,
                                     parallel=True))
        self.assertIn(f"sem -j 1 {tasks[0]}\n", text)


class TestDependencyScript(unittest.TestCase):
    """writeDependencyScript submits a job DAG in dependency order."""

    # A diamond, listed out of order: prep -> (train, bias) -> interp.
    _JOBSPECS = [["interp.slurm", ["train.slurm", "bias.slurm"]],
                 ["train.slurm", ["prep.slurm"]],
                 ["bias.slurm", ["prep.slurm"]],
                 ["prep.slurm", []]]

    def setUp(self) -> None:
        self.workDir = tempfile.mkdtemp()
        os.mkdir(os.path.join(self.workDir, "slurm"))
        os.mkdir(os.path.join(self.workDir, "logs"))
        self.cfg = slurm.configSlurm("~/.zshrc", _ENV, self.workDir)

    def tearDown(self) -> None:
        shutil.rmtree(self.workDir)

    def _submissions(self, text: str) -> list[tuple[str, str, str]]:
        """(job, dependency option or '', variable assigned) per sbatch call, in order.

        Each submission is one line, ``DEP_<n>=$(sbatch --parsable ... <job> | cut -d';' -f1)``.
        """
        ret = []
        for line in text.splitlines():
            m = re.fullmatch(r"(DEP_\d+)=\$\((sbatch .*) \| cut -d';' -f1\)", line)
            if m:
                job = m.group(2).split()[-1]
                dep = re.search(r"--dependency=(\S+)", m.group(2))
                ret.append((job, dep.group(1) if dep else "", m.group(1)))
        return ret

    def test_jobs_submitted_in_dependency_order_with_afterok(self) -> None:
        """Each job is submitted after its dependencies and waits on exactly their ids."""
        cancel = os.path.join(self.workDir, "cancel.zsh")
        slurm.writeDependencyScript(self.cfg, self._JOBSPECS, "runAll", cancelScript=cancel)
        fname = os.path.join(self.workDir, "slurm", "runAll.zsh")
        self.assertTrue(_isExecutable(fname))
        text = _read(fname)
        subs = self._submissions(text)
        order = [s[0] for s in subs]
        self.assertEqual(sorted(order), sorted(j for j, _ in self._JOBSPECS))
        varOf = {job: var for job, _, var in subs}
        for job, deps in self._JOBSPECS:
            with self.subTest(job=job):
                for d in deps:
                    self.assertLess(order.index(d), order.index(job))
                depOpt = dict((j, o) for j, o, _ in subs)[job]
                if deps:
                    self.assertTrue(depOpt.startswith("afterok:"))
                    self.assertEqual(sorted(depOpt.split(":")[1:]),
                                     sorted(f"${{{varOf[d]}}}" for d in deps))
                else:
                    self.assertEqual(depOpt, "")
        # One sbatch call per job, and each job id comes from that call's own output.
        sbatchLines = [line for line in text.splitlines() if "sbatch " in line]
        self.assertEqual(len(sbatchLines), len(self._JOBSPECS))
        self.assertTrue(all("sbatch --parsable --kill-on-invalid-dep=yes " in line
                            for line in sbatchLines))
        self.assertNotIn("squeue", text)
        self.assertEqual(len(set(varOf.values())), 4)
        # The cancel script collects one scancel per job and is made executable.
        self.assertIn(f"echo '#!/usr/bin/env zsh' > {cancel}\n", text)
        for var in varOf.values():
            self.assertIn(f'echo "scancel ${{{var}}}" >> {cancel}\n', text)
        self.assertTrue(text.rstrip().endswith(f"chmod +x {cancel}"))
        zsh = shutil.which("zsh")
        if zsh is not None:  # parse only (-n): nothing is executed; PATH is empty anyway
            proc = subprocess.run([zsh, "-n", fname], capture_output=True, text=True,
                                  env={"PATH": ""}, timeout=30, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_base_job_id_is_added_to_every_dependency(self) -> None:
        """baseJobId 12345: roots wait on it alone; other jobs on it plus their deps."""
        slurm.writeDependencyScript(self.cfg, self._JOBSPECS, "runAfter", baseJobId=12345)
        subs = self._submissions(_read(os.path.join(self.workDir, "slurm", "runAfter.zsh")))
        depOpts = {job: opt for job, opt, _ in subs}
        self.assertEqual(depOpts["prep.slurm"], "afterok:12345")
        for job in ("train.slurm", "bias.slurm", "interp.slurm"):
            self.assertTrue(depOpts[job].startswith("afterok:12345:"), depOpts[job])

    def test_local_dependency_script_runs_jobs_in_order(self) -> None:
        """local=True: no sbatch; each job runs in dependency order, logged to step_NNN.log."""
        slurm.writeDependencyScript(self.cfg, self._JOBSPECS, "runLocal", local=True)
        text = _read(os.path.join(self.workDir, "slurm", "runLocal.zsh"))
        self.assertNotIn("sbatch", text)
        runs = re.findall(r"^(\S+) \|& tee (\S+)$", text, flags=re.MULTILINE)
        order = [job for job, _ in runs]
        for job, deps in self._JOBSPECS:
            for d in deps:
                self.assertLess(order.index(d), order.index(job))
        self.assertEqual([log for _, log in runs],
                         [f"{self.workDir}/logs/step_{i:03d}.log" for i in range(4)])

    def test_unsatisfiable_dependencies_are_refused(self) -> None:
        """A cycle or a dependency on an unknown job raises instead of writing a script."""
        logUtils.getLogger()  # create BPReveal's logger now, so assertLogs can capture it
        for specs in ([["a", ["b"]], ["b", ["a"]]], [["a", ["missing"]]]):
            with self.subTest(specs=specs), self.assertRaises(AssertionError), \
                    self.assertLogs("BPReveal", level="ERROR") as logs:
                slurm.writeDependencyScript(self.cfg, specs, "broken")
            self.assertIn("Failed to satisfy jobs", logs.output[0])
        self.assertFalse(os.path.exists(os.path.join(self.workDir, "slurm", "broken.zsh")))

    def test_missing_directories_are_reported(self) -> None:
        """The config may come first; the script writers need slurm/ and (mostly) logs/.

        configSlurm and configSlurmLocal don't touch the disk, so a workflow can build its
        config before it creates the working directory. No function creates a directory.
        Without ``slurm``, every writer raises FileNotFoundError naming it. Without ``logs``,
        jobsNonGpu, jobsGpu and writeDependencyScript (SLURM and local) raise
        FileNotFoundError naming it and write nothing, while jobsLocal, whose scripts write no
        logs, still works. With both directories, everything works.
        """
        projDir = os.path.join(self.workDir, "project")  # does not exist yet
        cfg = slurm.configSlurm("~/.zshrc", _ENV, projDir)
        localCfg = slurm.configSlurmLocal("~/.zshrc", _ENV, projDir, cpus=4, memory=8)
        slurmDir = os.path.join(projDir, "slurm")
        logDir = os.path.join(projDir, "logs")

        def depScript(config: dict, name: str, local: bool) -> str:
            """Write a dependency script and return its path (the function returns None)."""
            slurm.writeDependencyScript(config, self._JOBSPECS, name, local=local)
            return os.path.join(slurmDir, f"{name}.zsh")

        def localJob() -> str:
            """Write a jobsLocal script and return its path."""
            return slurm.jobsLocal(localCfg, ["echo hi"], "loc")

        # Writer name -> zero-argument call that writes one script and returns its path.
        # Each of these needs logs/ as well as slurm/.
        needLogs = {
            "jobsNonGpu": lambda: slurm.jobsNonGpu(cfg, ["echo hi"], "cpu", 1, 4, "00:10:00"),
            "jobsGpu": lambda: slurm.jobsGpu(cfg, ["echo hi"], "gpu", 1, 4, "00:10:00"),
            "writeDependencyScript": lambda: depScript(cfg, "runAll", False),
            "writeDependencyScript local": lambda: depScript(localCfg, "runLocal", True)}

        def assertReportsMissing(writers: dict, missingDir: str) -> None:
            """Each writer raises FileNotFoundError whose message names missingDir."""
            for name, write in writers.items():
                with self.subTest(writer=name, missing=os.path.basename(missingDir)):
                    with self.assertRaises(FileNotFoundError) as cm:
                        write()
                    self.assertIn(missingDir, str(cm.exception))

        # logs/ but no slurm/. open() on the script path would raise the same error type
        # naming the same directory, so this phase checks what the user sees, not which
        # line raised it.
        os.makedirs(logDir)
        assertReportsMissing(needLogs | {"jobsLocal": localJob}, slurmDir)
        self.assertFalse(os.path.exists(slurmDir))
        # slurm/ but no logs/.
        os.rmdir(logDir)
        os.mkdir(slurmDir)
        assertReportsMissing(needLogs, logDir)
        self.assertEqual(os.listdir(slurmDir), [])
        self.assertTrue(os.path.isfile(localJob()))
        # Both.
        os.mkdir(logDir)
        for name, write in needLogs.items():
            with self.subTest(writer=name):
                self.assertTrue(os.path.isfile(write()))


load_tests = suiteSetup.subprocessLoadTests(tags=set())


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
