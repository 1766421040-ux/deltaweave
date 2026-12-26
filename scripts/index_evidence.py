"""Condense two local Simple JSON captures into offline, file-level commitments.

No package distributions are fetched. The optional "online" operation accepts
only the eight pinned official core-metadata sidecars, without following redirects.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import email
from email.utils import parsedate_to_datetime
import hashlib
import json
from pathlib import Path
import re
import urllib.request

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name, parse_sdist_filename, parse_wheel_filename
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "data/public/pypi-catalog.json"
ARTIFACTS = ("before.tsv", "after.tsv", "observations.json", "selected.json")
SHA = re.compile(r"[0-9a-f]{64}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pairs(items):
    result = dict(items)
    require(len(items) == len(result), "Duplicate JSON key")
    return result


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=pairs)


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        if isinstance(value, str):
            stream.write(value)
        else:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def timestamp(value):
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(result.tzinfo is not None, "Expected timezone in timestamp")
    return result.astimezone(timezone.utc)


def describe(file):
    # Distinguish False (not yanked) from a string, even an empty reason.
    core = file.get("core-metadata", file.get("dist-info-metadata"))
    return {"filename": file["filename"], "sha256": file["hashes"]["sha256"],
            "core_sha256": core.get("sha256") if isinstance(core, dict) else None,
            "upload_time": file["upload-time"], "requires_python": file["requires-python"],
            "yanked": file["yanked"]}


def from_selected(record):
    return {"filename": record["filename"], "sha256": record["wheel_sha256"],
            "core_sha256": record["metadata_sha256"], "upload_time": record["upload_time"],
            "requires_python": record["requires_python"],
            "yanked": (record["yanked_reason"] if record["yanked_reason"] is not None
                       else record["yanked"])}


def fingerprint(descriptor):
    fields = ("filename", "sha256", "core_sha256", "upload_time", "requires_python", "yanked")
    require(set(descriptor) == set(fields), "Unexpected file descriptor")
    require(SHA.fullmatch(descriptor["sha256"]) and
            (descriptor["core_sha256"] is None or SHA.fullmatch(descriptor["core_sha256"])),
            "Invalid file or metadata digest")
    require(type(descriptor["yanked"]) in (bool, str), "Missing yank status")
    encoded = json.dumps(descriptor, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha(encoded.encode("utf-8"))


def classify(project, file):
    name = file["filename"]
    if name.endswith(".whl"):
        project_name, version, _, tags = parse_wheel_filename(name)
        universal = any(t.abi == "none" and t.platform == "any"
                        and t.interpreter in {"py2", "py3"} for t in tags)
        kind = "universal" if universal else "other_wheel"
    else:
        project_name, version = parse_sdist_filename(name)
        kind = "sdist"
    require(canonicalize_name(project_name) == project, "Distribution project differs")
    return kind, str(version)


def choose(project, additions):
    candidates = defaultdict(list)
    versions = set()
    for file in additions:
        kind, version = classify(project, file)
        versions.add(version)
        if kind == "universal" and file["core_sha256"]:
            candidates[version].append(file)
    require(versions == set(candidates), "A new release lacks a hash-bound universal wheel")
    return {v: min(items, key=lambda f: f["filename"]) for v, items in candidates.items()}


def valid_url(url, filename):
    require(re.fullmatch(r"[A-Za-z0-9_.-]+\.whl", filename) and
            re.fullmatch(r"https://files\.pythonhosted\.org/packages/[a-f0-9]{2}/"
                         r"[a-f0-9]{2}/[a-f0-9]{60}/" + re.escape(filename) + r"\.metadata", url),
            "Expected an official wheel metadata sidecar")


def selected(project, version, file, observed_at, url, raw):
    valid_url(url, file["filename"])
    require(sha(raw) == file["core_sha256"], "Core metadata SHA-256 differs")
    msg = email.message_from_bytes(raw)
    require(len(msg.get_all("Name", [])) == len(msg.get_all("Version", [])) == 1
            and canonicalize_name(msg["Name"]) == project and msg["Version"] == version,
            "Core metadata identity differs")
    require(msg.get("Requires-Python") == file["requires_python"], "Python constraint differs")
    yanked = file["yanked"]
    return {
        "project": project, "version": version, "filename": file["filename"],
        "metadata_url": url, "metadata_sha256": file["core_sha256"], "wheel_sha256": file["sha256"],
        "requires_python": msg.get("Requires-Python"), "requires_dist": msg.get_all("Requires-Dist", []),
        "provides_extra": msg.get_all("Provides-Extra", []), "yanked": yanked is not False,
        "yanked_reason": yanked if isinstance(yanked, str) else None,
        "upload_time": file["upload_time"], "observed_at": observed_at,
    }


def source_data(path, project):
    doc = read(path)
    require(canonicalize_name(doc["name"]) == project, "Index project differs")
    files = {f["filename"]: f for f in doc["files"]}
    require(len(files) == len(doc["files"]), "Duplicate filename")
    summary = {"sha256": sha(path.read_bytes()), "serial": int(doc["meta"]["_last-serial"]),
               "versions": sorted(doc["versions"]), "files": len(files)}
    return summary, files


def capture(before_dir, after_dir, metadata_dir):
    """Read existing archives, checking the old raw bytes against the public pins."""
    catalog = read(CATALOG)
    observations, records, before, after = [], [], [], []
    for source in catalog["sources"]:
        name = source["project"]
        a, left = source_data(before_dir / f"{name}-index.json", name)
        b, right = source_data(after_dir / f"{name}.json", name)
        require(a["sha256"] == source["sha256"] and a["serial"] == int(source["serial"]),
                "Original index is not the pinned capture")
        response = (after_dir / f"{name}.headers").read_bytes().split(b"\n", 1)[1]
        headers = email.message_from_bytes(response)
        require(b["serial"] == int(headers["X-PyPI-Last-Serial"]), "Response serial mismatch")
        b["observed_at"] = parsedate_to_datetime(headers["Date"]).astimezone(timezone.utc).isoformat()
        require(left.keys() <= right.keys(), "A previous file disappeared")
        require(all(describe(left[k]) == describe(right[k]) for k in left),
                "A previous file changed")
        for files, output in ((left, before), (right, after)):
            output.extend(name + "\t" + fingerprint(describe(f)) + "\n" for f in files.values())
        new = [describe(right[k]) for k in sorted(right.keys() - left.keys())]
        old_wheels = [describe(f) for f in left.values() if f["filename"].endswith(".whl")]
        eligible = [f for f in old_wheels if f["yanked"] is False and f["core_sha256"]
                    and classify(name, f)[0] == "universal"
                    and not Version(classify(name, f)[1]).is_prerelease]
        a["highest_stable_wheel"] = max(eligible, key=lambda f: Version(classify(name, f)[1]))
        observations.append({"project": name, "old": a, "new": b, "added": new})
        for version, file in choose(name, new).items():
            filename = file["filename"]
            url = right[filename]["url"].split("#")[0] + ".metadata"
            valid_url(url, filename)
            records.append(selected(name, version, file, b["observed_at"], url,
                                    (metadata_dir / (filename + ".metadata")).read_bytes()))
    return dict(zip(ARTIFACTS, ("".join(sorted(before)), "".join(sorted(after)), observations, records)))


def inventory(path):
    output = defaultdict(set)
    for line in path.read_text(encoding="utf-8").splitlines():
        project, digest = line.split("\t")
        require(SHA.fullmatch(digest) and digest not in output[project], "Invalid or duplicate file digest")
        output[project].add(digest)
    return output


def inspect(directory):
    catalog = read(CATALOG)
    sources = {s["project"]: s for s in catalog["sources"]}
    old, added = catalog["records"], read(directory / "selected.json")
    observations = read(directory / "observations.json")
    before, after = (inventory(directory / name) for name in ARTIFACTS[:2])
    require(len(sources) == len(observations) == 12 and len(old) == 37 and not catalog["missing"]
            and before.keys() == after.keys() == sources.keys() == {x["project"] for x in observations},
            "Missing project or baseline")
    selected_rows = {(r["project"], r["version"]): r for r in added}
    require(len(added) == len(selected_rows) == 8, "Expected eight distinct new project versions")
    for record in old:
        require(fingerprint(from_selected(record)) in before[record["project"]],
                "Old selection missing from the original inventory")
    projects = []
    kinds = defaultdict(int)
    for snapshot in observations:
        name, a, b = snapshot["project"], snapshot["old"], snapshot["new"]
        require(a["sha256"] == sources[name]["sha256"] and a["serial"] == int(sources[name]["serial"])
                and b["serial"] >= a["serial"] and SHA.fullmatch(b["sha256"]),
                "Observation is not tied to the original source")
        first, second = before[name], after[name]
        additions = snapshot["added"]
        require(len(first) == a["files"] and len(second) == b["files"] and first <= second,
                "File count differs or a previous fingerprint disappeared")
        require(len(additions) == len(second - first) == len({f["filename"] for f in additions})
                and {fingerprint(f) for f in additions} == second - first,
                "New file descriptions do not cover the complete observed difference")
        top = a["highest_stable_wheel"]
        require(fingerprint(top) in first and top["yanked"] is False
                and classify(name, top)[0] == "universal", "Old sampling example unverified")
        chosen = choose(name, additions)
        require(set(a["versions"]) < set(b["versions"]) if chosen else a["versions"] == b["versions"],
                "Previous versions are missing")
        require(set(b["versions"]) - set(a["versions"]) == set(chosen)
                and len(a["versions"]) == len(set(a["versions"]))
                and len(b["versions"]) == len(set(b["versions"])), "Version delta differs")
        require(timestamp(catalog["observed_at"]) < timestamp(b["observed_at"]), "Reversed observations")
        for file in additions:
            require(timestamp(catalog["observed_at"]) < timestamp(file["upload_time"])
                    <= timestamp(b["observed_at"]), "Unexpected upload time")
            kinds[classify(name, file)[0]] += 1
        for version, file in chosen.items():
            record = selected_rows.pop((name, version), None)
            require(record and from_selected(record) == file and record["observed_at"] == b["observed_at"]
                    and record["yanked"] is (file["yanked"] is not False), "Selected record mismatch")
            valid_url(record["metadata_url"], file["filename"])
            SpecifierSet(record["requires_python"] or "")
            for text in record["requires_dist"]:
                Requirement(text)
        projects.append({
            "project": name, "old_files": len(first), "new_files": len(second),
            "old_versions": len(a["versions"]), "new_versions": len(b["versions"]),
            "old_serial": a["serial"], "new_serial": b["serial"],
            "old_highest_stable_wheel": top["filename"], "added_versions": sorted(chosen),
            "observed_at": b["observed_at"],
        })
    require(not selected_rows, "Extra selected records")
    totals = {key: sum(p[key] for p in projects)
              for key in ("old_files", "new_files", "old_versions", "new_versions")}
    return old, added, {
        **totals, "projects": projects, "added_file_types": dict(kinds), "additions": added,
        "old_candidates": len(old), "new_candidates": len(old) + len(added),
        "old_observed_at": catalog["observed_at"],
        "new_observed_at": max(row["observed_at"] for row in projects),
        "new_observed_from": min(row["observed_at"] for row in projects),
    }


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("Unexpected redirect")


def audit_sidecars(directory, opener=None):
    """Optional network check of selected declarations only, never a wheel download."""
    _, records, _ = inspect(directory)
    if opener is None:
        opener = urllib.request.build_opener(NoRedirect())
    for row in records:
        url = row["metadata_url"]
        valid_url(url, row["filename"])
        with opener.open(url, timeout=30) as response:
            raw = response.read(1_000_001)
        require(len(raw) <= 1_000_000, "Unexpectedly large sidecar")
        rebuilt = selected(row["project"], row["version"], from_selected(row), row["observed_at"], url, raw)
        require(rebuilt == row, "Archived declarations differ from the official metadata")
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    for op in ("capture", "audit", "online"):
        sub = commands.add_parser(op)
        sub.add_argument("directory", type=Path)
        if op != "online":
            sub.add_argument("--before", type=Path, required=True)
            sub.add_argument("--after", type=Path, required=True)
            sub.add_argument("--metadata", type=Path, required=True)
    args = parser.parse_args()
    if args.operation == "online":
        print("Verified metadata sidecars:", audit_sidecars(args.directory))
        return
    files = capture(args.before, args.after, args.metadata)
    if args.operation == "capture":
        args.directory.mkdir(exist_ok=False, parents=True)
        for name, value in files.items():
            write(args.directory / name, value)
    else:
        for name, expected in files.items():
            path = args.directory / name
            actual = path.read_text(encoding="utf-8") if isinstance(expected, str) else read(path)
            require(actual == expected, "Evidence differs from raw capture: " + name)
    _, _, result = inspect(args.directory)
    print(f"{result['old_files']} to {result['new_files']} files; {len(result['additions'])} selected")


if __name__ == "__main__":
    main()
