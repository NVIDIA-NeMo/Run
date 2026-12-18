# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# /// script
# dependencies = ["pyyaml>=6.0,<7"]
# ///
"""Check workflow token scopes, pins and the changelog label script offline."""

import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github/workflows"
EXPRESSION = re.compile(r"\$\{\{\s*(.*?)\s*\}\}")
PINNED = re.compile(r"^[\w.-]+/[\w./-]+@[0-9a-f]{40}$")
SECRET_REFERENCE = re.compile(r"secrets\.(\w+)")
READ_ONLY_JOBS = {
    "copyright-check.yml": ["copyright-check"],
    "detect-secrets.yml": ["secrets-detector"],
    "install.yml": ["test"],
    "nightly.yml": ["format", "lint", "test"],
    "release-docs.yml": ["build-docs"],
    "ruff-format.yml": ["format"],
    "ruff-lint.yml": ["lint"],
    "spelling.yml": ["typos"],
    "test.yml": ["test"],
}
TEST_JOB_SECRETS = {("test.yml", "test"): {"CODECOV_TOKEN"}}
DOCS_SECRETS = (
    "AWS_ASSUME_ROLE_ARN",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AKAMAI_HOST",
    "AKAMAI_CLIENT_TOKEN",
    "AKAMAI_CLIENT_SECRET",
    "AKAMAI_ACCESS_TOKEN",
    "S3_BUCKET_NAME",
)
CONTENTS_READ_PUBLISHERS = {
    "release-docs.yml": ["publish-docs"],
    "release-nightly-docs.yml": ["call-release-docs"],
}
WRITE_JOBS = {
    ("nightly.yml", "tag"): {"contents": "write"},
    ("changelog-build.yml", "changelog"): {"contents": "write", "pull-requests": "write"},
}
LABEL_HARNESS = r"""
const fs = require('fs');
const calls = [];
const github = {rest: {issues: {
  getLabel: async (args) => {
    calls.push(['getLabel', args]);
    const error = new Error('Not Found');
    error.status = 404;
    throw error;
  },
  createLabel: async (args) => { calls.push(['createLabel', args]); },
}}};
const context = {repo: {owner: 'NVIDIA-NeMo', repo: 'Run'}};
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
const script = fs.readFileSync(process.argv[2], 'utf8');
new AsyncFunction('require', 'github', 'context', script)(require, github, context)
  .then(() => fs.writeFileSync(process.argv[3], JSON.stringify(calls)))
  .catch((error) => { console.error(error); process.exit(1); });
"""


def load(name: str) -> dict:
    """Load one workflow file.

    Args:
        name: File name under `.github/workflows`.

    Returns:
        The parsed workflow.
    """
    return yaml.safe_load((WORKFLOWS / name).read_text())


def steps_using(job: dict, action: str) -> list[dict]:
    """Return the steps of a job that use an action.

    Args:
        job: Parsed job.
        action: Action repository, such as `actions/checkout`.

    Returns:
        Matching steps in order.
    """
    return [step for step in job.get("steps", []) if step.get("uses", "").startswith(action + "@")]


def step_named(job: dict, name: str) -> dict:
    """Return the step with a given name.

    Args:
        job: Parsed job.
        name: Step name.

    Returns:
        The matching step.
    """
    return next(step for step in job["steps"] if step.get("name") == name)


def render(text: str, context: dict[str, str]) -> str:
    """Substitute `${{ }}` expressions the way the runner does before a step starts.

    Args:
        text: Step text containing expressions.
        context: Value for each expression.

    Returns:
        The rendered text.
    """
    return EXPRESSION.sub(lambda match: context[match[1]], text)


class TestJobsAreReadOnly(unittest.TestCase):
    """Test, lint and build jobs hold Contents read, no persisted token and no new secret."""

    def test_read_only_permissions(self) -> None:
        """Each listed job, and each docs publisher, declares exactly Contents read."""
        groups = [*READ_ONLY_JOBS.items(), *CONTENTS_READ_PUBLISHERS.items()]
        for name, job_ids in groups:
            for job_id in job_ids:
                with self.subTest(workflow=name, job=job_id):
                    self.assertEqual(
                        load(name)["jobs"][job_id]["permissions"], {"contents": "read"}
                    )

    def test_checkouts_do_not_persist_credentials(self) -> None:
        """Every checkout in a listed job, in CodeQL and in publish-docs drops the token."""
        jobs = [(name, job_id) for name, ids in READ_ONLY_JOBS.items() for job_id in ids]
        extra = [("codeql.yml", "analyze"), ("release-docs.yml", "publish-docs")]
        for name, job_id in [*jobs, *extra]:
            for step in steps_using(load(name)["jobs"][job_id], "actions/checkout"):
                with self.subTest(workflow=name, job=job_id):
                    self.assertIs(step["with"]["persist-credentials"], False)

    def test_codeql_keeps_its_scopes(self) -> None:
        """CodeQL keeps the scopes it needs to upload code-scanning results."""
        permissions = load("codeql.yml")["jobs"]["analyze"]["permissions"]
        expected = {"actions": "read", "contents": "read", "security-events": "write"}
        self.assertEqual(permissions, expected)

    def test_no_new_named_secrets(self) -> None:
        """Listed jobs inherit no secrets and name none beyond today's Codecov token."""
        for name, job_ids in READ_ONLY_JOBS.items():
            for job_id in job_ids:
                job = load(name)["jobs"][job_id]
                found = set(SECRET_REFERENCE.findall(yaml.safe_dump(job)))
                with self.subTest(workflow=name, job=job_id):
                    self.assertNotIn("secrets", job)
                    self.assertEqual(found, TEST_JOB_SECRETS.get((name, job_id), set()))

    def test_nightly_docs_passes_docs_secrets_by_name(self) -> None:
        """The nightly docs call passes only the secrets publish-docs reads, all declared."""
        job = load("release-nightly-docs.yml")["jobs"]["call-release-docs"]
        self.assertEqual(
            job["secrets"], {name: f"${{{{ secrets.{name} }}}}" for name in DOCS_SECRETS}
        )
        docs = load("release-docs.yml")
        declared = docs.get("on", docs.get(True))["workflow_call"]["secrets"]
        self.assertEqual(declared, {name: {"required": False} for name in DOCS_SECRETS})
        publisher = docs["jobs"]["publish-docs"]
        self.assertEqual(
            set(SECRET_REFERENCE.findall(yaml.safe_dump(publisher))), set(DOCS_SECRETS)
        )


class WriteJobsAreScoped(unittest.TestCase):
    """Jobs that write with the workflow token hold only the scopes their API calls use."""

    def test_write_job_permissions(self) -> None:
        """The nightly tag job and the changelog job declare exactly their write scopes."""
        for (name, job_id), expected in WRITE_JOBS.items():
            with self.subTest(workflow=name, job=job_id):
                self.assertEqual(load(name)["jobs"][job_id].get("permissions"), expected)


@unittest.skipUnless(shutil.which("node"), "node is required to run the github-script body")
class ChangelogLabel(unittest.TestCase):
    """The release label script treats the release branch input as data."""

    def run_label_script(self, release_branch: str, sentinel: Path) -> list:
        """Render and run the label step the way the runner and github-script would.

        Args:
            release_branch: The `release-branch` dispatch input.
            sentinel: File a hostile input would try to create.

        Returns:
            The recorded GitHub API calls.
        """
        step = step_named(
            load("changelog-build.yml")["jobs"]["changelog"], "Create or update label"
        )
        context = {"inputs.release-branch": release_branch}
        env = {key: render(str(value), context) for key, value in step.get("env", {}).items()}
        script = sentinel.parent / "script.js"
        script.write_text(render(step["with"]["script"], context))
        harness = sentinel.parent / "harness.js"
        harness.write_text(LABEL_HARNESS)
        calls = sentinel.parent / "calls.json"
        result = subprocess.run(
            ["node", str(harness), str(script), str(calls)],
            env={**os.environ, **env, "SENTINEL": str(sentinel)},
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(calls.read_text())

    def test_valid_branch_creates_same_label(self) -> None:
        """A normal release branch creates the same label as before."""
        with tempfile.TemporaryDirectory() as tmp:
            calls = self.run_label_script("r2.1.0", Path(tmp) / "sentinel")
        created = {"name": "r2.1.0", "color": "0366d6", "description": "Release r2.1.0"}
        self.assertEqual(
            calls[-1], ["createLabel", {"owner": "NVIDIA-NeMo", "repo": "Run", **created}]
        )

    def test_hostile_branch_stays_literal(self) -> None:
        """Quotes and code in the input become part of the label name and never run."""
        hostile = "r2.1.0'; require('fs').writeFileSync(process.env.SENTINEL, 'x'); '"
        with tempfile.TemporaryDirectory() as tmp:
            sentinel = Path(tmp) / "sentinel"
            calls = self.run_label_script(hostile, sentinel)
            self.assertFalse(sentinel.exists())
        self.assertEqual(calls[-1][1]["name"], hostile)


class ThirdPartyCodeIsPinned(unittest.TestCase):
    """Every remote action, reusable workflow and shared checkout names a commit."""

    def test_uses_refs_are_commits(self) -> None:
        """Each non-local `uses:` ends in a 40-character commit SHA."""
        for path in sorted(WORKFLOWS.glob("*.y*ml")):
            for job_id, job in yaml.safe_load(path.read_text())["jobs"].items():
                refs = [job.get("uses")] + [step.get("uses") for step in job.get("steps", [])]
                for ref in filter(None, refs):
                    if not ref.startswith(("./", "$/")):
                        with self.subTest(workflow=path.name, job=job_id, ref=ref):
                            self.assertRegex(ref, PINNED)

    def test_publish_docs_checkout_is_a_commit(self) -> None:
        """The shared publish-docs action is checked out by commit."""
        job = load("release-docs.yml")["jobs"]["publish-docs"]
        (checkout,) = steps_using(job, "actions/checkout")
        self.assertRegex(checkout["with"]["ref"], r"^[0-9a-f]{40}$")


if __name__ == "__main__":
    unittest.main()
