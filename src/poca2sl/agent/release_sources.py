"""Snapshot the running Agent package alongside project-specific release inputs."""

import shutil
from pathlib import Path

from .common import AGENT_PACKAGE, AgentError, agent_source_files, sha, within


def snapshot_sources(root, out, project_files):
    files = {path.relative_to(root): path for path in project_files}
    package_prefix = Path("src/poca2sl/agent")
    for source in agent_source_files():
        files[package_prefix / source.relative_to(AGENT_PACKAGE)] = source

    records = []
    for name, source in sorted(files.items()):
        snapshot = Path("source") / name
        target = out / snapshot
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        record = {"path": str(name), "sha256": sha(source), "snapshot": str(snapshot)}
        if source.is_relative_to(AGENT_PACKAGE):
            record["package_path"] = str(source.relative_to(AGENT_PACKAGE))
        records.append(record)
    return records


def verify_sources(root, release, records):
    for record in records:
        if "package_path" in record:
            source = within(AGENT_PACKAGE, record["package_path"])
        else:
            source = within(root, record["path"])
        snapshot = within(release, record["snapshot"])
        if sha(source) != record["sha256"] or sha(snapshot) != record["sha256"]:
            raise AgentError("frozen_source_changed:" + record["path"])
