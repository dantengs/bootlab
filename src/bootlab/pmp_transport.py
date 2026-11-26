#!/usr/bin/python3
"""Transport one persistent Hyperion launcher into a required Slurm node.

SSH only starts the launcher. Slurm owns the remote process and all its children;
numerical values use Hyperion's original lossless Binary protocol.
"""
import base64
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import socket


def physical_core_count(cpus, root=Path('/sys/devices/system/cpu')):
    return len({((root/f'cpu{cpu}/topology/physical_package_id').read_text().strip(),
                 (root/f'cpu{cpu}/topology/core_id').read_text().strip()) for cpu in cpus})


def main():
    if sys.argv[1] == '--inside':
        expected=int(sys.argv[2])
        context=Path(sys.argv[3])
        allowed=sorted(os.sched_getaffinity(0))
        actual=physical_core_count(allowed)
        record=dict(node=socket.gethostname(),pid=os.getpid(),expected_physical_cores=expected,
                    actual_physical_cores=actual,allowed_logical_cpus=allowed,ok=actual==expected)
        (context.parent/('affinity-'+socket.gethostname()+'.json')).write_text(json.dumps(record,indent=2)+'\n')
        if actual!=expected:
            raise SystemExit(f'physical CPU budget mismatch: expected {expected}, observed {actual}')
        os.execvp(sys.argv[4],sys.argv[4:])
    if sys.argv[1] == "--node":
        _, _, context, host, encoded = sys.argv
        cfg = json.loads(Path(context).read_text())
        if host not in cfg["hosts"]:
            raise SystemExit("worker outside required allocation")
        worker = json.loads(base64.b64decode(encoded))
        # An SSH-launched srun does not inherit the batch step's
        # SLURM_THREADS_PER_CORE=1. With explicit cpu-bind, hint alone left the
        # remote task with SMT siblings counted against cpus-per-task on 9755.
        cmd = ["srun", "--overlap", "--exact", "--threads-per-core=1", "--cpu-bind=cores",
               "--nodes=1", "--ntasks=1", "--ntasks-per-node=1", "--immediate=30",
               "--jobid=" + cfg["env"]["SLURM_JOB_ID"], "--nodelist=" + host,
               "--cpus-per-task=" + str(cfg["cores"]), "--mem=" + str(cfg["mem_mb"]),
               cfg["apptainer"], "exec"]
        for bind in cfg["binds"]:
            cmd += ["--bind", bind]
        env = dict(cfg["env"], SLURMD_NODENAME=host,
                   HYP_SITE_DIR="/opt/bootlab/site", LD_LIBRARY_PATH="/opt/bootlab/gen/lib")
        cmd += [cfg["sif"], "env", *[f"{k}={v}" for k, v in env.items()],
                '/usr/bin/python3',cfg['transport'],'--inside',str(cfg['cores']),context,*worker]
        os.execvp(cmd[0], cmd)
    context = os.environ["BOOTLAB_PMP_CONTEXT"]
    cfg = json.loads(Path(context).read_text())
    host, command = sys.argv[1:]
    if host not in cfg["hosts"]:
        raise SystemExit("worker outside required allocation")
    outer = shlex.split(command)
    if outer[:2] != ["sh", "-c"] or len(outer) != 3:
        raise SystemExit("unexpected Hyperion transport command")
    worker = shlex.split(outer[2])
    if worker[0] != "nohup" or worker[-1] != "&":
        raise SystemExit("unexpected Hyperion launcher command")
    encoded = base64.b64encode(json.dumps(worker[1:-1]).encode()).decode()
    args = [cfg["python"], cfg["transport"], "--node", context, host, encoded]
    logfile = str(Path(context).parent / ("launcher-" + host + ".log"))
    remote = "nohup " + shlex.join(args) + " >" + shlex.quote(logfile) + " 2>&1 </dev/null &"
    subprocess.run(["/usr/bin/ssh", "-F", "/dev/null", "-n", "-o", "ConnectTimeout=15",
                    "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                    "-o", "UserKnownHostsFile=" + cfg["known_hosts"] + " " + os.path.expanduser("~/.ssh/known_hosts"),
                    host, remote], check=True)


if __name__ == "__main__":
    main()
