#!/usr/bin/env python3
"""Preserve and seal the live SweRV wt_wl_300 route past an old timeout.

This is an operational recovery tool for the one canonical process tree that
was launched with the historical 86,400-second DRT limit.  It never launches
a second detailed router.  Before the old limit expires it stops only the GNU
``timeout`` supervisor, lets its existing make/OpenROAD process group finish,
then reproduces the ordinary label_fidelity.sh finish, collection, validation,
and atomic manifest-sealing steps.

The default mode is read-only preflight.  ``--execute`` is required before any
signal, artifact write, make invocation, or process cleanup can occur.
"""

import argparse
import datetime
import hashlib
import json
import math
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import time


CASE = "wt_wl_300"
CIRCUIT = "swerv"
FLOW_VARIANT = "fidelity_wt_wl_300"
MAKE_ARGS = ["RTLMP_WIRELENGTH_WT=300"]
FLOW_ARGS = ["SKIP_REPAIR_DESIGN=1"]
STAGES = ["floorplan", "prects", "cts", "grt", "drt", "finish"]


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read_bytes(path):
    with open(path, "rb") as stream:
        return stream.read()


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def atomic_json(path, value, mode=None):
    path = pathlib.Path(path)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with open(temporary, "x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    if mode is not None:
        os.chmod(temporary, mode)
    os.replace(temporary, path)


def cmdline(pid):
    raw = read_bytes(f"/proc/{pid}/cmdline")
    return [part.decode("utf-8", "surrogateescape")
            for part in raw.rstrip(b"\0").split(b"\0")]


def environ(pid):
    raw = read_bytes(f"/proc/{pid}/environ")
    result = {}
    for item in raw.rstrip(b"\0").split(b"\0"):
        key, separator, value = item.partition(b"=")
        if separator:
            result[key.decode("utf-8", "surrogateescape")] = value.decode(
                "utf-8", "surrogateescape")
    return result


def proc_stat(pid):
    text = pathlib.Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    _, fields_text = text.rsplit(") ", 1)
    fields = fields_text.split()
    return {
        "state": fields[0],
        "ppid": int(fields[1]),
        "pgrp": int(fields[2]),
        "ticks": int(fields[11]) + int(fields[12]),
        "start_ticks": int(fields[19]),
        "exit_code": int(fields[49]),
    }


def elapsed_seconds(pid):
    ticks_per_second = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
    uptime = float(pathlib.Path("/proc/uptime").read_text().split()[0])
    return int(uptime - proc_stat(pid)["start_ticks"] / ticks_per_second)


def pid_exists(pid):
    return pathlib.Path(f"/proc/{pid}/stat").is_file()


def wait_state(pid, expected, timeout_seconds=10):
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            if proc_stat(pid)["state"] in expected:
                return True
        except FileNotFoundError:
            return False
        time.sleep(0.1)
    return False


def append_fsynced(path, text):
    with open(path, "a", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())


def parse_stage_times(path):
    rows = [line.rstrip("\n").split("\t")
            for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if not rows or rows[0] != [
            "stage", "start_epoch", "end_epoch", "seconds"]:
        raise ValueError("stage_times.tsv header is invalid")
    parsed = []
    for row in rows[1:]:
        if len(row) != 4:
            raise ValueError("stage_times.tsv row width is invalid")
        start, end, seconds = map(int, row[1:])
        if end < start or seconds != end - start:
            raise ValueError("stage_times.tsv interval is invalid")
        parsed.append((row[0], start, end, seconds))
    return parsed


class Guardian:
    def __init__(self, args):
        self.args = args
        self.root = pathlib.Path(args.root).resolve()
        self.repo = pathlib.Path(args.repo).resolve()
        self.artifact_root = self.root / "label_fidelity" / "raw"
        self.artifact = self.artifact_root / CIRCUIT / CASE
        self.flow = pathlib.Path(args.flow_dir).resolve()
        self.result = self.flow / "results/nangate45/swerv_wrapper" / FLOW_VARIANT
        self.log = self.flow / "logs/nangate45/swerv_wrapper" / FLOW_VARIANT
        self.flow_log = self.artifact / "flow.log"
        self.stage_times = self.artifact / "stage_times.tsv"
        self.validator = self.repo / "scripts/validate_fidelity_artifact.py"
        self.audit_python = pathlib.Path(args.audit_python).resolve()
        self.extension_record = self.artifact / "timeout_extension.json"
        self.events = []

    def validator_command(self, require_manifest=False):
        command = [
            str(self.audit_python), str(self.validator),
            "--artifact_root", str(self.artifact_root),
            "--circuit", CIRCUIT, "--config", CASE,
        ]
        if require_manifest:
            command.append("--require_manifest")
        return command

    def manifest_valid(self):
        manifest = self.artifact / "manifest.json"
        if not manifest.is_file():
            return False
        return subprocess.run(
            self.validator_command(require_manifest=True),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            check=False).returncode == 0

    @staticmethod
    def require_tokens(command, required, label):
        missing = [token for token in required if token not in command]
        if missing:
            raise ValueError(f"{label} command lacks exact tokens: {missing}")

    def validate_process_tree(self, require_openroad=True):
        timeout_command = cmdline(self.args.timeout_pid)
        worker_command = cmdline(self.args.worker_pid)
        route_command = cmdline(self.args.route_make_pid)
        timeout_stat = proc_stat(self.args.timeout_pid)
        worker_stat = proc_stat(self.args.worker_pid)
        route_stat = proc_stat(self.args.route_make_pid)

        self.require_tokens(timeout_command, [
            "timeout", "--kill-after=60s", "86400", "make",
            f"FLOW_VARIANT={FLOW_VARIANT}", MAKE_ARGS[0], FLOW_ARGS[0],
            "route",
        ], "timeout")
        self.require_tokens(worker_command, [
            "bash", str(self.repo / "scripts/label_fidelity.sh"),
            CIRCUIT, str(self.artifact_root), "1", "4",
        ], "worker")
        self.require_tokens(route_command, [
            "make", f"FLOW_VARIANT={FLOW_VARIANT}", MAKE_ARGS[0],
            FLOW_ARGS[0], "route",
        ], "route make")
        if route_stat["ppid"] != self.args.timeout_pid:
            raise ValueError("route make is not the timeout's direct child")
        if route_stat["pgrp"] != self.args.timeout_pid:
            raise ValueError("route make process group differs from timeout PID")
        if timeout_stat["pgrp"] != self.args.timeout_pid:
            raise ValueError("timeout is not the route process-group leader")
        if environ(self.args.worker_pid).get("KEEP_FLOW_ARTIFACTS") != "1":
            raise ValueError("worker does not preserve flow artifacts")
        if worker_stat["state"] in {"Z", "X"}:
            raise ValueError("worker is not live")

        if require_openroad:
            openroad_command = cmdline(self.args.openroad_pid)
            openroad_stat = proc_stat(self.args.openroad_pid)
            self.require_tokens(openroad_command, [
                "-threads", "4", "-metrics",
                f"./logs/nangate45/swerv_wrapper/{FLOW_VARIANT}/5_2_route.json",
            ], "OpenROAD")
            if not any(token.endswith("/detail_route.tcl")
                       for token in openroad_command):
                raise ValueError("OpenROAD is not running detail_route.tcl")
            if openroad_stat["pgrp"] != self.args.timeout_pid:
                raise ValueError("OpenROAD process group differs from timeout PID")
            observed = []
            for proc in pathlib.Path("/proc").iterdir():
                if not proc.name.isdigit():
                    continue
                try:
                    command = cmdline(int(proc.name))
                except (FileNotFoundError, ProcessLookupError, PermissionError):
                    continue
                if command and os.path.basename(command[0]) == "openroad":
                    observed.append(int(proc.name))
            if observed != [self.args.openroad_pid]:
                raise ValueError(f"OpenROAD singleton check failed: {observed}")

    def validate_artifact_preflight(self):
        if self.manifest_valid():
            return "already_complete"
        if (self.artifact / "manifest.json").exists():
            raise ValueError("an unvalidated manifest already exists")
        if (self.artifact / "failed_stage.txt").exists():
            raise ValueError("failed_stage.txt already exists")
        rows = parse_stage_times(self.stage_times)
        if [row[0] for row in rows] != STAGES[:4]:
            raise ValueError("pre-extension stage sequence is not floorplan..grt")
        flow_text = self.flow_log.read_text(encoding="utf-8")
        required_once = [
            f"[{CIRCUIT}/{CASE}] floorplan -> floorplan",
            f"[{CIRCUIT}/{CASE}] prects -> do-place",
            f"[{CIRCUIT}/{CASE}] cts -> do-cts",
            f"[{CIRCUIT}/{CASE}] grt -> do-grt",
            f"[{CIRCUIT}/{CASE}] drt -> route",
            "Running global_route.tcl, stage 5_1_grt",
            "Running detail_route.tcl, stage 5_2_route",
        ]
        if any(flow_text.count(marker) != 1 for marker in required_once):
            raise ValueError("pre-extension flow markers are missing/duplicated")
        if flow_text.count(f"[{CIRCUIT}/{CASE}] finish -> do-finish") != 0:
            raise ValueError("finish marker already exists")
        return "ready"

    def preflight_report(self):
        artifact_state = self.validate_artifact_preflight()
        report = {
            "status": artifact_state,
            "checked_at_utc": utc_now(),
            "root": str(self.root),
            "repo": str(self.repo),
            "artifact": str(self.artifact),
            "execute": self.args.execute,
            "pause_after_seconds": self.args.pause_after_seconds,
            "processes": {},
        }
        if artifact_state == "already_complete":
            return report
        self.validate_process_tree()
        for label, pid in [
                ("worker", self.args.worker_pid),
                ("timeout", self.args.timeout_pid),
                ("route_make", self.args.route_make_pid),
                ("openroad", self.args.openroad_pid)]:
            state = proc_stat(pid)
            report["processes"][label] = {
                "pid": pid,
                "state": state["state"],
                "ppid": state["ppid"],
                "pgrp": state["pgrp"],
                "ticks": state["ticks"],
                "elapsed_seconds": elapsed_seconds(pid),
                "cmdline": cmdline(pid),
            }
        return report

    def record_event(self, event, **details):
        row = {"at_utc": utc_now(), "event": event, **details}
        self.events.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)

    def wait_until_pause_threshold(self):
        while True:
            if self.manifest_valid():
                self.record_event("canonical_manifest_completed_before_extension")
                return False
            if not pid_exists(self.args.timeout_pid):
                self.record_event("timeout_exited_before_extension")
                return False
            if not pid_exists(self.args.openroad_pid):
                self.record_event("openroad_exited_before_extension")
                return False
            current = elapsed_seconds(self.args.timeout_pid)
            remaining = self.args.pause_after_seconds - current
            if remaining <= 0:
                return True
            self.record_event("waiting", elapsed_seconds=current,
                              seconds_to_pause=remaining)
            time.sleep(min(self.args.poll_seconds, max(1, remaining)))

    def stop_timeout_safely(self):
        self.validate_process_tree()
        before_ticks = proc_stat(self.args.openroad_pid)["ticks"]
        time.sleep(self.args.health_sample_seconds)
        after_ticks = proc_stat(self.args.openroad_pid)["ticks"]
        if after_ticks <= before_ticks:
            raise RuntimeError("OpenROAD CPU ticks did not advance before pause")
        os.kill(self.args.timeout_pid, signal.SIGSTOP)
        if not wait_state(self.args.timeout_pid, {"T", "t"}):
            raise RuntimeError("timeout did not enter a stopped state")
        paused_ticks = proc_stat(self.args.openroad_pid)["ticks"]
        time.sleep(self.args.health_sample_seconds)
        try:
            continued_ticks = proc_stat(self.args.openroad_pid)["ticks"]
        except FileNotFoundError:
            # Completion in this short observation window is also safe: the
            # stopped timeout cannot replace it with a timeout failure, and
            # wait_for_existing_route still requires the complete clean DRT
            # payload before any artifact or worker state is changed.
            self.record_event(
                "openroad_exited_during_post_stop_sample",
                timeout_pid=self.args.timeout_pid,
                openroad_pid=self.args.openroad_pid)
            return
        if continued_ticks <= paused_ticks:
            os.kill(self.args.timeout_pid, signal.SIGCONT)
            raise RuntimeError(
                "OpenROAD did not advance after timeout pause; timeout resumed")
        self.record_event(
            "timeout_stopped_existing_route_continues",
            timeout_pid=self.args.timeout_pid,
            timeout_elapsed_seconds=elapsed_seconds(self.args.timeout_pid),
            openroad_pid=self.args.openroad_pid,
            openroad_ticks_before=paused_ticks,
            openroad_ticks_after=continued_ticks)

    def drt_outputs_valid(self):
        route_json = self.log / "5_2_route.json"
        route_log = self.log / "5_2_route.log"
        route_odb = self.result / "5_2_route.odb"
        if not all(path.is_file() and path.stat().st_size > 0
                   for path in [route_json, route_log, route_odb]):
            return False
        try:
            metrics = load_json(route_json)
            drc = float(metrics["detailedroute__route__drc_errors"])
            errors = float(metrics["detailedroute__flow__errors__count"])
        except (OSError, ValueError, KeyError, TypeError):
            return False
        text = route_log.read_text(encoding="utf-8", errors="replace")
        return (
            math.isfinite(drc) and drc >= 0
            and math.isfinite(errors) and errors == 0
            and text.count("[INFO DRT-0180] Post processing.") == 1
            and text.count("Elapsed time:") == 1
            and "[ERROR" not in text and "[FATAL" not in text
            and not (self.log / "5_2_route.tmp.log").exists()
        )

    def wait_for_existing_route(self):
        while pid_exists(self.args.openroad_pid):
            if proc_stat(self.args.timeout_pid)["state"] not in {"T", "t"}:
                raise RuntimeError("timeout supervisor is no longer stopped")
            self.record_event(
                "existing_route_active",
                openroad_ticks=proc_stat(self.args.openroad_pid)["ticks"],
                timeout_elapsed_seconds=elapsed_seconds(self.args.timeout_pid))
            time.sleep(self.args.poll_seconds)
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            route_state = None
            if pid_exists(self.args.route_make_pid):
                route_state = proc_stat(self.args.route_make_pid)["state"]
            if route_state in {None, "Z", "X"} and self.drt_outputs_valid():
                self.record_event(
                    "existing_route_completed",
                    route_make_state=route_state or "absent")
                return int(time.time())
            time.sleep(1)
        raise RuntimeError("route exited without a complete, clean DRT payload")

    def stop_worker(self):
        worker_command = cmdline(self.args.worker_pid)
        timeout_command = cmdline(self.args.timeout_pid)
        self.require_tokens(worker_command, [
            "bash", str(self.repo / "scripts/label_fidelity.sh"),
            CIRCUIT, str(self.artifact_root), "1", "4",
        ], "worker")
        self.require_tokens(timeout_command, [
            "timeout", "--kill-after=60s", "86400", "make",
            f"FLOW_VARIANT={FLOW_VARIANT}", MAKE_ARGS[0], FLOW_ARGS[0],
            "route",
        ], "timeout")
        if proc_stat(self.args.timeout_pid)["state"] not in {"T", "t"}:
            raise RuntimeError("timeout is not stopped before worker pause")
        if pid_exists(self.args.route_make_pid):
            route_state = proc_stat(self.args.route_make_pid)["state"]
            if route_state not in {"Z", "X"}:
                raise RuntimeError(
                    f"route make is still live before worker pause: {route_state}")
        os.kill(self.args.worker_pid, signal.SIGSTOP)
        if not wait_state(self.args.worker_pid, {"T", "t"}):
            raise RuntimeError("label-fidelity worker did not stop")
        self.record_event("label_fidelity_worker_stopped",
                          worker_pid=self.args.worker_pid)

    def run_finish(self, drt_end_epoch):
        rows = parse_stage_times(self.stage_times)
        if [row[0] for row in rows] != STAGES[:4]:
            raise RuntimeError("stage timing changed before manual completion")
        drt_start = rows[-1][2]
        if drt_end_epoch < drt_start:
            raise RuntimeError("DRT completion timestamp precedes GRT")
        append_fsynced(
            self.stage_times,
            f"drt\t{drt_start}\t{drt_end_epoch}\t{drt_end_epoch-drt_start}\n")

        finish_start = int(time.time())
        append_fsynced(
            self.flow_log,
            f"[{CIRCUIT}/{CASE}] finish -> do-finish\n")
        command = [
            "timeout", "--kill-after=60s", str(self.args.finish_timeout),
            "make", "-C", str(self.flow),
            f"SCRIPTS_DIR={self.args.flow_scripts_dir}",
            "NUM_CORES=4",
            f"DESIGN_CONFIG={self.args.design_config}",
            f"FLOW_VARIANT={FLOW_VARIANT}",
            *MAKE_ARGS, *FLOW_ARGS, "do-finish",
        ]
        with open(self.flow_log, "a", encoding="utf-8") as stream:
            completed = subprocess.run(
                command, stdout=stream, stderr=subprocess.STDOUT,
                check=False)
            stream.flush()
            os.fsync(stream.fileno())
        finish_end = int(time.time())
        append_fsynced(
            self.stage_times,
            f"finish\t{finish_start}\t{finish_end}\t{finish_end-finish_start}\n")
        if completed.returncode != 0:
            raise RuntimeError(
                f"manual do-finish returned {completed.returncode}")
        self.record_event("finish_completed", returncode=completed.returncode,
                          start_epoch=finish_start, end_epoch=finish_end)

    def collect(self):
        stage_dir = self.artifact / "stages"
        log_dir = self.artifact / "logs"
        stage_dir.mkdir(exist_ok=True)
        log_dir.mkdir(exist_ok=True)
        for name in [
                "3_5_place_dp.json", "4_1_cts.json", "5_1_grt.json",
                "5_2_route.json", "6_report.json"]:
            source = self.log / name
            if not source.is_file() or source.stat().st_size == 0:
                raise RuntimeError(f"required stage artifact missing: {source}")
            shutil.copyfile(source, stage_dir / name)
        for name in [
                "1_1_yosys.log", "2_3_floorplan_macro.log",
                "3_5_place_dp.log", "4_1_cts.log", "5_1_grt.log",
                "5_2_route.log", "6_report.log"]:
            source = self.log / name
            if source.is_file():
                shutil.copyfile(source, log_dir / name)
        final_def = self.result / "6_final.def"
        if not final_def.is_file() or final_def.stat().st_size == 0:
            raise RuntimeError("6_final.def is missing after finish")
        shutil.copyfile(final_def, self.artifact / "final.def")
        self.record_event("artifacts_collected")

    def validate_unsealed(self):
        output = self.artifact / "artifact_validation.json"
        temporary = output.with_name(f"{output.name}.tmp.{os.getpid()}")
        with open(temporary, "w", encoding="utf-8") as stream:
            completed = subprocess.run(
                self.validator_command(), stdout=stream,
                stderr=subprocess.STDOUT, check=False)
            stream.flush()
            os.fsync(stream.fileno())
        if completed.returncode != 0:
            raise RuntimeError("unsealed artifact validation failed")
        os.replace(temporary, output)
        report = load_json(output)
        if report.get("passed") is not True:
            raise RuntimeError("validator output does not report passed=true")
        self.record_event("unsealed_artifact_validation_passed")

    def write_extension_record(self, preflight, drt_end_epoch):
        record = {
            "schema_version": 1,
            "status": "success_pending_manifest",
            "created_at_utc": utc_now(),
            "purpose": (
                "Preserve the existing canonical SweRV wt_wl_300 DRT "
                "beyond its inherited 86400-second timeout without rerouting"),
            "canonical_identity": {
                "circuit": CIRCUIT,
                "config": CASE,
                "make_args": MAKE_ARGS,
                "flow_args": FLOW_ARGS,
                "flow_variant": FLOW_VARIANT,
            },
            "processes": preflight["processes"],
            "pause_after_seconds": self.args.pause_after_seconds,
            "drt_end_epoch": drt_end_epoch,
            "events": self.events,
            "guardian_script": str(pathlib.Path(__file__).resolve()),
            "guardian_script_sha256": sha256(pathlib.Path(__file__).resolve()),
        }
        atomic_json(self.extension_record, record, mode=0o444)

    def seal_manifest(self):
        path = self.artifact / "manifest.json"
        files = {}
        for item in sorted(self.artifact.rglob("*")):
            if not item.is_file():
                continue
            if item == path or item.name.startswith(path.name + ".tmp."):
                continue
            relative = str(item.relative_to(self.artifact))
            files[relative] = {
                "bytes": item.stat().st_size,
                "sha256": sha256(item),
            }
        manifest = {
            "status": "success",
            "circuit": CIRCUIT,
            "config": CASE,
            "design_key": "swerv_wrapper",
            "design_nickname": "swerv_wrapper",
            "flow_variant": FLOW_VARIANT,
            "make_args": MAKE_ARGS,
            "flow_args": FLOW_ARGS,
            "completed_at": time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "files": files,
        }
        atomic_json(path, manifest)
        completed = subprocess.run(
            self.validator_command(require_manifest=True),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, check=False)
        if completed.returncode != 0:
            path.unlink(missing_ok=True)
            raise RuntimeError(
                "sealed artifact validation failed: " + completed.stdout)
        self.record_event("sealed_manifest_validation_passed",
                          manifest_sha256=sha256(path))

    def retire_original_shells(self):
        if not self.manifest_valid():
            raise RuntimeError("refusing process cleanup without valid manifest")
        # SIGKILL cannot run the worker's failed-stage branch.  The worker is
        # stopped and still owns the DRT lock until this exact point, so the
        # gated fallback sees the already-valid canonical manifest on wakeup.
        os.kill(self.args.worker_pid, signal.SIGKILL)
        os.kill(self.args.timeout_pid, signal.SIGKILL)
        self.record_event("obsolete_stopped_shells_retired",
                          worker_pid=self.args.worker_pid,
                          timeout_pid=self.args.timeout_pid)

    def execute(self, preflight):
        if not self.wait_until_pause_threshold():
            return
        self.stop_timeout_safely()
        drt_end_epoch = self.wait_for_existing_route()
        self.stop_worker()
        self.run_finish(drt_end_epoch)
        self.collect()
        self.validate_unsealed()
        self.write_extension_record(preflight, drt_end_epoch)
        self.seal_manifest()
        self.retire_original_shells()


def positive_int(value):
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def main():
    home = pathlib.Path.home()
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--repo", default=str(home / "Code/PPAPlace"))
    parser.add_argument(
        "--flow-dir",
        default=str(home / "opt/ChiPBench/flow"))
    parser.add_argument(
        "--audit-python",
        default=str(home / "miniconda3/envs/dreamplace/bin/python"))
    parser.add_argument(
        "--flow-scripts-dir",
        default=(
            str(home / "experiments/ppaplace/reproduction/label_fidelity/"
                "workflow/chipbench_flow_scripts_repair_design_controls_v3_"
                "f22f08062418b3c121f1")))
    parser.add_argument(
        "--design-config",
        default=str(home / "opt/ChiPBench/flow/designs/"
                    "nangate45/swerv_wrapper/config.mk"))
    parser.add_argument("--worker-pid", required=True, type=positive_int)
    parser.add_argument("--timeout-pid", required=True, type=positive_int)
    parser.add_argument("--route-make-pid", required=True, type=positive_int)
    parser.add_argument("--openroad-pid", required=True, type=positive_int)
    parser.add_argument("--pause-after-seconds", type=positive_int,
                        default=72000)
    parser.add_argument("--poll-seconds", type=positive_int, default=60)
    parser.add_argument("--health-sample-seconds", type=positive_int,
                        default=15)
    parser.add_argument("--finish-timeout", type=positive_int, default=7200)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    guardian = Guardian(args)
    try:
        report = guardian.preflight_report()
        print(json.dumps(report, indent=2, sort_keys=True), flush=True)
        if args.execute and report["status"] == "ready":
            guardian.execute(report)
    except Exception as exc:
        failure = {
            "at_utc": utc_now(),
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "events": guardian.events,
        }
        print(json.dumps(failure, indent=2, sort_keys=True), file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
