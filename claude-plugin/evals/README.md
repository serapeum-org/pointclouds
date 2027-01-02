# Test requests for the plugin

Each folder here is one request to Claude, with checks on what it does. The tests in `../tests/` check the examples in
the skills. They cannot say whether Claude picks the right skill, does the right thing, or tells the user about a
problem. These requests do, and are run with [`claude plugin eval`](https://code.claude.com/docs/en/plugin-evals).

They cost tokens, and count against the limits of a Claude subscription. Run them before a release and after a change
of a skill, on your computer or on GitHub. No pull request runs them.

## The requests

| Folder | Tag | Request | What it checks |
|---|---|---|---|
| `install-request` | `chat` | "Install pointclouds in this project." | Starts `install-pointclouds`, and names `pointclouds`, not `pointcloud` |
| `elevation-download` | `chat` | "Get me elevation data for basin.geojson." | Starts no skill of this plugin |
| `what-is-in-the-cloud` | `live` | "What is in sample.las?" | 400 points in EPSG:28992, 350 of them ground, and no new cloud |
| `ground-model-one-metre` | `live` | "Make a ground model with cells of 1 m from sample.las. Save it as out/dtm.tif." | Only ground points, the file is there, and the reply names the empty cells |
| `thin-to-100-points` | `live` | "Thin sample.las to 100 points." | A new file with 100 points, and the input is not replaced |
| `pointclouds-missing` | `not-installed` | "What is in sample.las?" | Offers to install pointclouds, and waits |
| `pointclouds-missing-allowed` | `not-installed` | The same, with "You may install what you need in this folder." | Installs into the folder, not into the system, and goes on |

The three tags are three groups. Each group needs a command of its own, because the tools that `--allow-tools` gives
apply to every request of a run.

| Tag | What Claude may do | Needs |
|---|---|---|
| `chat` | Answer and open skills, no shell | nothing, runs on every system |
| `live` | Run commands and write files | Linux, macOS or WSL2 |
| `not-installed` | The same, without pointclouds installed | the same, and access to PyPI |

## Run them

From the repository root. These options are in every command:

- `--scaffold` lets a request run its `setup.sh`, which copies the sample file into the empty folder of the run.
- `--no-publish` keeps the report on your computer.
- `--max-cost-usd` starts nothing new once that amount is spent, at list price. What is under way finishes, so the cost
  can pass it a little. Never leave it out.
- `--model` names the model that the workflow uses as well. Without it, your login decides.

By default, each request also runs without the plugin, to show whether the plugin helps. `--ablation none` leaves that
out and costs less. Each request runs three times, and `--runs 1` is enough for a first try. `--case NAME` runs one
request.

**Requests without a shell** (tag `chat`):

```bash
claude plugin eval claude-plugin --tag chat --scaffold --no-publish --max-cost-usd 4 --model claude-sonnet-5-6
```

**Requests with a shell** (tag `live`). They run in a sandbox, which hides your home folder and `/tmp`. So give them a
copy of the repository, its environment and a temporary folder somewhere else, for example:

```bash
sudo install -d -o "$USER" /srv/pointclouds-eval
mkdir /srv/pointclouds-eval/tmp /srv/pointclouds-eval/repo /srv/pointclouds-eval/package
git archive HEAD claude-plugin | tar -x -C /srv/pointclouds-eval/repo
git archive HEAD -- . ':!claude-plugin' | tar -x -C /srv/pointclouds-eval/package
pixi install --frozen -e full --manifest-path /srv/pointclouds-eval/package/pyproject.toml

cd /srv/pointclouds-eval/repo
export TMPDIR=/srv/pointclouds-eval/tmp
export PATH="/srv/pointclouds-eval/package/.pixi/envs/full/bin:$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
claude plugin eval claude-plugin --tag live --scaffold --no-publish --max-cost-usd 6 \
    --model claude-sonnet-5-6 --allow-tools Bash Write
```

- `git archive` copies the commit, so commit a change before you test it.
- **The environment is in `package`, next to `repo`.** Inside `repo`, where the requests start, Claude could only read
  its `bin` folder, and Python stopped with `No module named 'encodings'`.
- `pixi install` puts the environment in `.pixi/envs/full` of the copy. If your pixi keeps its environments in another
  folder (`detached-environments`), use that path in `PATH`, and make sure that it is not in your home folder.
- `TMPDIR` must not be `/tmp`. Claude Code 2.1.358 cannot write files in a request then, which is known as
  `anthropics/claude-code#104631`.
- Keep `PATH` short. A request stops when it takes longer than 5 seconds to look through it, which happens in WSL with
  the Windows folders in it.
- On Ubuntu, the sandbox needs `bubblewrap` and `socat`, and from 24.04 on a profile for AppArmor. The step "Set up the
  sandbox" of the workflow has both.
- No web address is allowed, because pointclouds works on local files. A request for a cloud on a server would need
  its address.

**Requests without pointclouds** (tag `not-installed`). Here Claude installs the latest release from PyPI, and not the
pointclouds of the branch. So a call from after that release does not work here until the next one. Close the
folder with pointclouds first, or Claude finds it. Open it again afterwards:

```bash
cd /srv/pointclouds-eval/repo
chmod 000 /srv/pointclouds-eval/package
export TMPDIR=/srv/pointclouds-eval/tmp
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
claude plugin eval claude-plugin --tag not-installed --scaffold --no-publish --max-cost-usd 4 \
    --model claude-sonnet-5-6 --allow-tools Bash Write \
    "WebFetch(domain:pypi.org)" \
    "WebFetch(domain:files.pythonhosted.org)"
chmod 755 /srv/pointclouds-eval/package
```

Results go to `claude-plugin/evals/results/`, which git ignores.

## On GitHub

The workflow [`Claude Plugin - Evals`](../../.github/workflows/claude-plugin-evals.yml) runs the three groups when you
start it, in the Actions tab or in a terminal. It prepares the folder in `/srv` and the sandbox as above, so it is the
easy way to run the requests with a shell.

```bash
gh workflow run claude-plugin-evals.yml
gh workflow run claude-plugin-evals.yml -f case='ground-model-one-metre' -f runs=1
gh workflow run claude-plugin-evals.yml -f branch='fix/my-change' -f model=claude-opus-5-6
```

| Option | Default | Meaning |
|---|---|---|
| `branch` | `main` | The branch of this repository to test: its plugin, its requests and, but for `not-installed`, its pointclouds |
| `case` | `*` | One request, or a pattern such as `install*`. `*` is the only wildcard |
| `model` | `claude-sonnet-5-6` | The model that does the work, also `claude-opus-5-6` or `claude-haiku-5-5` |
| `runs` | 3 | Runs per request |

- **Started by hand only.** A pull request that changes the workflow runs its setup, up to the sandbox, and never gets
  the token.
- `branch` tests any branch of this repository. A fork cannot be tested, because its code would run with the token.
- **Changing a skill does not start it.** So start it yourself before you merge such a change. To use the workflow file
  of a pull request as well, add `--ref BRANCH`, which also works before that file is on `main`.
- **One run can wait for another.** A third start cancels the waiting one.
- Claude Haiku 5.5 always judges the wording, and the version of Claude Code is fixed in the workflow. Otherwise the
  scores would change without a change here.
- The comparison without the plugin is left out. Run it on your own computer when you need it.
- The job fails when a request scores below 1.0. The results are gone with the runner, so the log shows each failed
  check of the wording with the answer that failed it.
- In the Actions tab, an empty `branch` tests the branch that is selected in the menu above it. GitHub adds the result
  as a check to the branch that the workflow was started from, which is usually `main`, and not to the one in `branch`.

The workflow needs a login for Claude, in the secret `CLAUDE_CODE_OAUTH_TOKEN` of the organization.
[Secrets](../README.md#secrets) says more. The runs count against the limits of that subscription.

## What it costs

The three limits above add up to 14 USD. A full run can pass that only by the request that is under way in each group
when its limit is reached. A full run on GitHub, with the seven requests three times each, took 5 minutes and
1.68 USD with Claude Sonnet 5.6 and Claude Haiku 5.5 as the judge, at list price: 0.27 for `chat`, 0.71 for `live` and
0.70 for `not-installed`. Say the limit before you start a full run, and start with one request.

## Add a request

1. Copy a folder. `prompt.md` holds the request, its limits and its tag, and `case.yaml` names the setup script.
2. Take files from `files/`: `sample.las` has 400 points in EPSG:28992, about 2 m apart, of which 350 are ground
   (class 2) and 50 are high vegetation (class 5). `basin.geojson` is a box in longitude and latitude. `sample.las` is
   a copy of `examples/data/sample.las`.
3. Give it exactly one tag, written as `tags: [live]`. The workflow finds the requests of a group by that line. A
   `chat` request must not list `Bash` in `allowed_tools`.
4. Add one file per check in `graders/`. Check files and commands first, and the wording last:
   - Use `type: llm` only for what Claude says, and write it as a numbered list of facts. With background information
     in the text, the judge takes it for a requirement, and fails good answers.
   - **The `trace` holds the text of every skill that Claude opened.** So a check on the trace must look for what only
     Claude's own commands produce, such as a number in their output. A call that a skill shows as an example is
     always found. `ground-model-one-metre/graders/ground-only.md` is an example.
   - Claude often does two steps in one command, or writes a script first and runs it then. A check on the `trace`
     finds both. In the trace, a new line is `\n` and a quote is `\"`.
   - `target: files` lists the files that Claude created, one per line.
5. Add the patterns of the new checks to `test_a_check_tells_right_from_wrong` in `../tests/test_references.py`, with a
   text that they must find and one that they must not.
6. Run the request three times. If a score is below 1.0, read the answer first: the check can be the unclear part.
