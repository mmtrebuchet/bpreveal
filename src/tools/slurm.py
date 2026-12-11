"""Handy functions for dealing with slurm.

Pedantic note: If you have multiple commands in one string,
it's best to separate them with ``&&`` rather than ``;`` or ``\\n``.
If you use ``;``, then if the first command fails but the second
succeeds, the whole thing will count as succeeding:
``false; true`` will exit successfully but ``false && true``
will exit as a failure and slurm won't think your job worked.
"""
import os
from stat import S_IEXEC
from bpreveal import logUtils
DEFAULT_MODULES = ("bedtools", "meme", "bedops", "ucsc", "bowtie2", "samtools",
                   "sratoolkit")


def _checkDirectories(workingDirectory: str) -> None:
    """Raise FileNotFoundError if logs and slurm directories don't exist.

    Slurm doesn't create the directory for a job's log file. If it's missing, the job
    still runs but writes no log at all.
    """
    logDir = os.path.join(workingDirectory, "logs")
    if not os.path.isdir(logDir):
        raise FileNotFoundError(f"The log directory {logDir} does not exist. "
                                "Create it before generating job scripts.")
    slurmDir = os.path.join(workingDirectory, "slurm")
    if not os.path.isdir(slurmDir):
        raise FileNotFoundError(f"The slurm directory {slurmDir} does not exist. "
                                "Create it before generating job scripts.")


def configSlurm(shellRcFiles: list[str] | str, envName: str, workingDirectory: str,
                maxJobs: int = 10, modules: tuple[str, ...] = DEFAULT_MODULES) -> dict:
    """Generate a configuration dictionary for running jobs with slurm.

    :param maxJobs: Maximum number of array jobs to run at once.
    :param shellRcFiles: Path(s) of shell rc files to ``source`` in the generated
        script, in order. Use absolute paths, or paths that are valid from the
        directory the job runs in. A single string names one file.
    :param envName: The name of the conda environment to activate in the job.
    :param workingDirectory: The directory where your code is based. Slurm
        scripts will be placed in <workingDirectory>/slurm/<jobName>.slurm, and
        logs will be in <workingDirectory>/logs/<jobName>_<jobId>.out (for an array
        job, <jobName>_<arrayJobId>_<taskId>.out).
        Before you actually build any job scripts, the ``slurm/`` and
        ``logs/`` directories must exist.
    :param modules: A list of modules that should be loaded before the job starts.
        Default: bedtools, meme, bedops, ucsc, bowtie2, samtools, and sratoolkit.
    :return: A configuration dictionary with the keys ``workDir``, ``sourceShell``,
        ``condaString``, ``gpuType``, ``maxJobs`` and ``moduleString``. ``gpuType`` is
        ``"any"``. To request a specific GPU type in :py:func:`jobsGpu`, set it
        yourself, for example ``cfg["gpuType"] = "a100"``. The partitions are fixed:
        ``compute`` for :py:func:`jobsNonGpu` and ``gpu`` for :py:func:`jobsGpu`.
    """
    if isinstance(shellRcFiles, str):
        shellRcFiles = [shellRcFiles]
    sourceShell = "".join(f"source {rcFile}\n" for rcFile in shellRcFiles)

    moduleString = "\n".join([f"ml {module}" for module in modules])

    assert envName != "ml", "Loading the bpreveal module is no longer supported."

    condaString = "conda deactivate\n"
    condaString += f"conda activate {envName}\n"

    return {"workDir": workingDirectory, "sourceShell": sourceShell, "condaString": condaString,
            "gpuType": "any", "maxJobs": maxJobs, "moduleString": moduleString}


def configSlurmLocal(shellRcFiles: list[str] | str, envName: str, workingDirectory: str,
                     cpus: int, memory: int) -> dict:
    """Generate a configuration dictionary for running jobs with slurm.

    :param shellRcFiles: Path(s) of shell rc files to ``source`` in the generated
        script, in order. Use absolute paths, or paths that are valid from the
        directory the job runs in. A single string names one file.
    :param envName: The name of the conda environment to activate.
    :param workingDirectory: The directory where your code is based.
        Shell scripts will be placed in <workingDirectory>/slurm/<jobName>.zsh.
        :py:func:`jobsLocal` scripts write no logs and so you only need
        to have a ``slurm/`` directory.
        However, :py:func:`writeDependencyScript`
        with ``local=True`` logs each step to <workingDirectory>/logs/step_NNN.log
        and so for that you will also need a ``logs/`` directory.
    :param cpus: How many total CPUs are available on this machine?
    :param memory: How much memory (in GiB) is available for these jobs, in total?
    :return: A configuration dictionary with the keys ``workDir``, ``sourceShell``,
        ``condaString``, ``cpus`` and ``memory``.
    """
    if isinstance(shellRcFiles, str):
        shellRcFiles = [shellRcFiles]
    sourceShell = "".join(f"source {rcFile}\n" for rcFile in shellRcFiles)

    condaString = "conda deactivate\n"
    condaString += f"conda activate {envName}\n"

    return {"workDir": workingDirectory, "sourceShell": sourceShell, "condaString": condaString,
            "cpus": cpus, "memory": memory}


LOCAL_HEADER = """#!/usr/bin/env zsh

{sourcerc:s}

#Get bedtools on the path, this is needed for teak.
export PATH=$PATH:/n/apps/CentOS7/bin

{condastring:s}
"""

SLURM_HEADER_ARRAY = """#SBATCH --output={workDir:s}/logs/{jobName:s}_%A_%a.out
#SBATCH --array=1-{numJobs:d}%{maxJobs:d}
"""

SLURM_HEADER_NO_ARRAY = """#SBATCH --output={workDir:s}/logs/{jobName:s}_%j.out
"""

SLURM_HEADER_NOGPU = """#!/usr/bin/env zsh
#SBATCH --job-name {jobName:s}
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={ntasks:d}
#SBATCH --nodes=1
#SBATCH --mem={mem:d}gb
#SBATCH --time={time:s}
#SBATCH --partition=compute
{arrayHeader:s}

{sourcerc:s}

{moduleString:s}

{condastring:s}
"""


def jobsNonGpu(config: dict, tasks: list[str], jobName: str,
               ntasks: int, mem: int, time: str, extraHeader: str = "") -> str:
    """Run a job on a non-gpu node.

    :param extraHeader: Any additional text to add to the job script.
        This is added right before the jobs themselves, after the modules are loaded
        and conda is activated.
    :param config: The configuration dict generated by configSlurm.
    :param tasks: A list of strings, each giving the commands for one job.
    :param jobName: The name of the job for logging and the slurm file.
    :param ntasks: How many CPUs should be used?
    :param mem: How much memory (in GiB) should be allocated
    :param time: How long should the job run, in the format "hh:mm:ss"
    :return: A string giving the name of the slurm job script that was generated.
    :raise FileNotFoundError: If <workDir>/logs or <workDir>/slurm doesn't exist.
    """
    _checkDirectories(config["workDir"])
    if len(tasks) == 1:
        arrayPart = SLURM_HEADER_NO_ARRAY.format(workDir=config["workDir"],
                                                 jobName=jobName)
    else:
        arrayPart = SLURM_HEADER_ARRAY.format(workDir=config["workDir"],
                                              jobName=jobName, numJobs=len(tasks),
                                              maxJobs=config["maxJobs"])

    cmd = SLURM_HEADER_NOGPU.format(jobName=jobName, ntasks=ntasks, mem=mem,
                                    time=time, arrayHeader=arrayPart,
                                    sourcerc=config["sourceShell"],
                                    workDir=config["workDir"], condastring=config["condaString"],
                                    moduleString=config["moduleString"])
    cmd += extraHeader + "\n\n"
    if len(tasks) == 1:
        cmd += f"{tasks[0]}\n"
    else:
        # One if/elif chain, so the script's exit status is that of the task that ran
        # (and afterok dependencies see a failed task). An id with no task is an error.
        for i, task in enumerate(tasks):
            keyword = "if" if i == 0 else "elif"
            cmd += f"{keyword} [[ ${{SLURM_ARRAY_TASK_ID}} == {i + 1} ]] ; then\n"
            cmd += f"    {task}\n"
        cmd += "else\n"
        cmd += "    echo \"No task for SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}\" >&2\n"
        cmd += "    exit 1\n"
        cmd += "fi\n\n"
    outFname = config["workDir"] + f"/slurm/{jobName}.slurm"
    with open(outFname, "w") as fp:
        fp.write(cmd)
    return outFname


def jobsLocal(config: dict, tasks: list[str], jobName: str, ntasks: int | None = None,
              mem: int | None = None, time: str | None = None,
              extraHeader: str = "", parallel: bool = False) -> str:
    """Write a local zsh script that runs the tasks, one after another or with GNU ``sem``.

    :param extraHeader: Any additional text to add to the script. It goes after the rc
        files are sourced and conda is activated, right before the tasks.
    :param config: The configuration dict generated by configSlurmLocal. One from
        configSlurm works only with parallel=False.
    :param tasks: A list of strings, each giving the commands for one job.
    :param jobName: The name of the job for logging and the slurm file.
    :param ntasks: If parallel is used, this is how many cores *each* job will use.
    :param mem: If parallel is used, this is how much memory *each* job will use.
    :param time: Ignored
    :param parallel: Should jobs be run in parallel? Only possible if ntasks and mem
        are specified. This uses GNU parallel's ``sem``, which must be on your PATH.
    :return: A string giving the name of the slurm job script that was generated.
    """
    del time
    condaString = config["condaString"]

    cmd = LOCAL_HEADER.format(
        sourcerc=config["sourceShell"], condastring=condaString)
    cmd += "\n" + extraHeader + "\n"
    if parallel:
        maxJobsCpu = config["cpus"] // ntasks
        maxJobsMem = config["memory"] // mem
        maxJobs = max(1, min(maxJobsCpu, maxJobsMem))
        for task in tasks:
            cmd += f"sem -j {maxJobs} {task}\n"
        cmd += "sem --wait\n"
    else:
        for task in tasks:
            cmd += f"{task}\n"
    scriptFname = config["workDir"] + f"/slurm/{jobName}.zsh"
    with open(scriptFname, "w") as fp:
        fp.write(cmd)
    # Chmod the file to add execute perms.
    os.chmod(scriptFname, mode=os.stat(scriptFname).st_mode | S_IEXEC)
    return scriptFname


SLURM_HEADER_GPU = """#!/usr/bin/env zsh
#SBATCH --job-name {jobName:s}
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={ntasks:d}
#SBATCH --nodes=1
#SBATCH --mem={mem:d}gb
#SBATCH --time={time:s}
#SBATCH --partition=gpu
#SBATCH --gres gpu{gpuStr:s}:1
{arrayHeader:s}

{sourcerc:s}
{moduleString:s}
{condastring:s}

"""


def jobsGpu(config: dict, tasks: list[str], jobName: str, ntasks: int, mem: int,
            time: str, extraHeader: str = "") -> str:
    """Run a job on a gpu node.

    :param extraHeader: Any additional text to add to the job script.
    :param config: The configuration dict generated by configSlurm.
    :param tasks: A list of strings, each giving the commands for one job.
    :param jobName: The name of the job for logging and the slurm file.
    :param ntasks: How many CPUs should be used?
    :param mem: How much memory (in GiB) should be allocated
    :param time: How long should the job run, in the format "hh:mm:ss"
    :return: A string giving the name of the slurm job script that was generated.
    :raise FileNotFoundError: If <workDir>/logs or <workDir>/slurm doesn't exist.
    """
    _checkDirectories(config["workDir"])
    if len(tasks) == 1:
        arrayPart = SLURM_HEADER_NO_ARRAY.format(workDir=config["workDir"],
                                                 jobName=jobName)
    else:
        arrayPart = SLURM_HEADER_ARRAY.format(workDir=config["workDir"],
                                              jobName=jobName, numJobs=len(tasks),
                                              maxJobs=config["maxJobs"])
    if config["gpuType"] == "any":
        gpuStr = ""
    else:
        gpuStr = f":{config["gpuType"]}"
    cmd = SLURM_HEADER_GPU.format(jobName=jobName, ntasks=ntasks, mem=mem,
                                  time=time, arrayHeader=arrayPart, sourcerc=config["sourceShell"],
                                  workdir=config["workDir"], condastring=config["condaString"],
                                  gpuStr=gpuStr, moduleString=config["moduleString"])
    cmd += extraHeader + "\n\n"

    if len(tasks) == 1:
        cmd += f"{tasks[0]}\n"
    else:
        # One if/elif chain, so the script's exit status is that of the task that ran
        # (and afterok dependencies see a failed task). An id with no task is an error.
        for i, task in enumerate(tasks):
            keyword = "if" if i == 0 else "elif"
            cmd += f"{keyword} [[ ${{SLURM_ARRAY_TASK_ID}} == {i + 1} ]] ; then\n"
            cmd += f"    {task}\n"
        cmd += "else\n"
        cmd += "    echo \"No task for SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}\" >&2\n"
        cmd += "    exit 1\n"
        cmd += "fi\n\n"
    outFname = config["workDir"] + f"/slurm/{jobName}.slurm"
    with open(outFname, "w") as fp:
        fp.write(cmd)
    return outFname


def _buildJobTree(jobspecs: list[list[str | list[str]]]) -> tuple[list[str], dict[str, int]]:
    jobsRemaining = jobspecs[:]
    jobOrder = []
    depsSatisfied = []
    while len(jobsRemaining):
        newRemaining = []
        for js in jobsRemaining:
            job, deps = js
            addJob = True
            for dep in deps:
                if dep not in depsSatisfied:
                    addJob = False
            if addJob:
                depsSatisfied.append(job)
                jobOrder.append(js)
            else:
                newRemaining.append(js)
        if len(newRemaining) == len(jobsRemaining):
            logUtils.error("Failed to satisfy jobs! Remaining jobs:")
            for j in jobsRemaining:
                logUtils.error(str(j))
            logUtils.error("Satisfied dependencies:")
            for j in depsSatisfied:
                logUtils.error(str(j))
            assert False
        jobsRemaining = newRemaining

    jobToDepNumber = {}
    i = 1
    for jobSpec in jobOrder:
        job, deps = jobSpec
        jobToDepNumber[job] = i
        i += 1
    return jobOrder, jobToDepNumber


def writeDependencyScript(config: dict, jobspecs: list[list[str | list[str]]],
                          wholeJobName: str, baseJobId: int | None = None,
                          local: bool = False,
                          cancelScript: str | None = None) -> None:
    """Write a bash script that queues up a set of jobs with a given dependency structure.

    :param config: The configuration dict from configSlurm.
    :param jobspecs: A jobspec is a tuple of (str, [str,str,str,...])
        where the first string is the name of the slurm file to run.
        The strings after it are the names of the slurm files that the
        job needs to finish before it can run (i.e., its dependencies).
    :param wholeJobName: The name of the script file to generate (excluding extension)
    :param baseJobId: If provided, make all jobs depend on this job ID.
        (This is useful for adding tasks to an already-running workflow.)
    :param local: Should this be run locally? If so, just write a shell script that runs
        all the jobs, with no slurm dependency stuff.
    :param cancelScript: Name of a script to write that contains commands to
        cancel all of the jobs in this array (including extension)
    :raise FileNotFoundError: If <workDir>/logs or <workDir>/slurm doesn't exist.
    """
    _checkDirectories(config["workDir"])
    outFname = config["workDir"] + f"/slurm/{wholeJobName}.zsh"
    jobOrder, jobToDepNumber = _buildJobTree(jobspecs)

    with open(outFname, "w") as fp:
        fp.write("#!/usr/bin/env zsh\n")
        if cancelScript is not None:
            fp.write(f"echo '#!/usr/bin/env zsh' > {cancelScript}\n")
        i = 0
        for jobSpec in jobOrder:
            job, deps = jobSpec
            if local:
                dl = ", ".join(deps)
                fp.write(f"echo 'Satisfied {dl}'\n")
                logFile = f'{config["workDir"]}/logs/step_{i:03d}.log'
                fp.write(f"echo 'log for job {job}' > {logFile}\n")
                fp.write(f"{job} |& tee {logFile}\n")
                fp.write(f"echo 'Completed {job}'\n")
                i += 1
                continue
            # First, create the dependency string.
            depNumber = jobToDepNumber[job]
            if baseJobId is not None:
                depStr = f" --dependency=afterok:{baseJobId}"
            else:
                depStr = ""
            if len(deps):
                depStr = " --dependency=afterok"
                if baseJobId is not None:
                    depStr += f":{baseJobId}"
                for dep in deps:
                    depStr = depStr + \
                        f":${{DEP_{jobToDepNumber[dep]}}}"
            # --parsable makes sbatch print just "jobId" (or "jobId;cluster").
            batchStr = f"sbatch --parsable --kill-on-invalid-dep=yes {depStr} {job}"
            fp.write(f"DEP_{depNumber}=$({batchStr} | cut -d';' -f1)\n")
            fp.write(f"echo \"job '{job}' got dependency ${{DEP_{depNumber}}}\"\n")
            if cancelScript is not None:
                fp.write(f'echo "scancel ${{DEP_{depNumber}}}" >> {cancelScript}\n')
        if cancelScript is not None:
            fp.write(f"chmod +x {cancelScript}")
    # Add execute permissions.
    os.chmod(outFname, mode=os.stat(outFname).st_mode | S_IEXEC)

# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
