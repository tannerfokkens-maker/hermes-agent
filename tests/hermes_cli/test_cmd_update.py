"""Tests for cmd_update branch-aware update behavior."""

import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hermes_cli.main import cmd_update


def _make_run_side_effect(
    branch="main",
    *,
    upstream_ref=None,
    remote_branch_exists=True,
    default_ref="origin/main",
    commit_count="0",
):
    """Build a side_effect function for subprocess.run that simulates git commands."""

    def side_effect(cmd, **kwargs):
        joined = " ".join(str(c) for c in cmd)

        # git rev-parse --abbrev-ref --symbolic-full-name @{upstream}
        if "@{upstream}" in joined:
            if upstream_ref is None:
                raise subprocess.CalledProcessError(returncode=128, cmd=cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout=f"{upstream_ref}\n", stderr="")

        # git rev-parse --abbrev-ref HEAD  (get current branch)
        if "rev-parse" in joined and "--abbrev-ref" in joined:
            return subprocess.CompletedProcess(cmd, 0, stdout=f"{branch}\n", stderr="")

        # git show-ref --verify --quiet refs/remotes/origin/{branch}
        if "show-ref" in joined and "refs/remotes/" in joined:
            rc = 0 if remote_branch_exists else 1
            return subprocess.CompletedProcess(cmd, rc, stdout="", stderr="")

        # git symbolic-ref --quiet --short refs/remotes/origin/HEAD
        if "symbolic-ref" in joined and "refs/remotes/origin/HEAD" in joined:
            return subprocess.CompletedProcess(cmd, 0, stdout=f"{default_ref}\n", stderr="")

        # git rev-list HEAD..target --count
        if "rev-list" in joined:
            return subprocess.CompletedProcess(cmd, 0, stdout=f"{commit_count}\n", stderr="")

        # Fallback: return a successful CompletedProcess with empty stdout
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    return side_effect


@pytest.fixture
def mock_args():
    return SimpleNamespace()


class TestCmdUpdateBranchFallback:
    """cmd_update updates the current checkout using the appropriate strategy."""

    @patch("shutil.which", return_value=None)
    @patch("subprocess.run")
    def test_update_rebases_local_branch_onto_default_when_branch_not_on_remote(
        self, mock_run, _mock_which, mock_args, capsys
    ):
        mock_run.side_effect = _make_run_side_effect(
            branch="local/tanner-memory-lmstudio",
            upstream_ref=None,
            remote_branch_exists=False,
            default_ref="origin/main",
            commit_count="3",
        )

        cmd_update(mock_args)

        commands = [" ".join(str(a) for a in c.args[0]) for c in mock_run.call_args_list]

        # rev-list should use origin/main, not origin/fix/stoicneko
        rev_list_cmds = [c for c in commands if "rev-list" in c]
        assert len(rev_list_cmds) == 1
        assert "origin/main" in rev_list_cmds[0]
        assert "origin/local/tanner-memory-lmstudio" not in rev_list_cmds[0]

        rebase_cmds = [c for c in commands if " rebase " in f" {c} "]
        assert len(rebase_cmds) == 1
        assert "rebase origin/main" in rebase_cmds[0]

        pull_cmds = [c for c in commands if " pull " in f" {c} "]
        assert len(pull_cmds) == 0

    @patch("shutil.which", return_value=None)
    @patch("subprocess.run")
    def test_update_uses_pull_when_current_branch_tracks_matching_remote_branch(
        self, mock_run, _mock_which, mock_args, capsys
    ):
        mock_run.side_effect = _make_run_side_effect(
            branch="main",
            upstream_ref="origin/main",
            commit_count="2",
        )

        cmd_update(mock_args)

        commands = [" ".join(str(a) for a in c.args[0]) for c in mock_run.call_args_list]

        rev_list_cmds = [c for c in commands if "rev-list" in c]
        assert len(rev_list_cmds) == 1
        assert "origin/main" in rev_list_cmds[0]

        pull_cmds = [c for c in commands if "pull" in c]
        assert len(pull_cmds) == 1
        assert "--ff-only origin main" in pull_cmds[0]

    @patch("shutil.which", return_value=None)
    @patch("subprocess.run")
    def test_update_rebases_onto_upstream_when_branch_tracks_origin_main(
        self, mock_run, _mock_which, mock_args, capsys
    ):
        mock_run.side_effect = _make_run_side_effect(
            branch="local/tanner-memory-lmstudio",
            upstream_ref="origin/main",
            commit_count="2",
        )

        cmd_update(mock_args)

        commands = [" ".join(str(a) for a in c.args[0]) for c in mock_run.call_args_list]
        rebase_cmds = [c for c in commands if " rebase " in f" {c} "]
        assert len(rebase_cmds) == 1
        assert "rebase origin/main" in rebase_cmds[0]

    @patch("shutil.which", return_value=None)
    @patch("subprocess.run")
    def test_update_already_up_to_date(
        self, mock_run, _mock_which, mock_args, capsys
    ):
        mock_run.side_effect = _make_run_side_effect(
            branch="main",
            upstream_ref="origin/main",
            commit_count="0",
        )

        cmd_update(mock_args)

        captured = capsys.readouterr()
        assert "Already up to date!" in captured.out

        # Should NOT have called pull
        commands = [" ".join(str(a) for a in c.args[0]) for c in mock_run.call_args_list]
        pull_cmds = [c for c in commands if "pull" in c]
        assert len(pull_cmds) == 0
