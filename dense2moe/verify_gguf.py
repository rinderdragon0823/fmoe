"""Run llama.cpp binaries against a produced GGUF and report what they said.

Two checks, both upstream binaries - no re-implementation of the format:

    llama-completion -m model.gguf -p "hello" -n 4 -no-cnv  -> generation works
    llama-perplexity -m model.gguf -f corpus.txt -c 128     -> PPL (optionally
                                                              asserted)

`llama-completion` is used for raw text, not `llama-cli`: llama-cli's chat REPL
(added in b12777) interleaves `> ` prompts and template markers with the
generated text, which corrupts anything that parses the output.  llama-cli is
kept only as a fallback when a build does not ship llama-completion.

`check(expect_ppl=..., ppl_tol=...)` turns perplexity into a real regression
test: the value must stay within the tolerance of the recorded expectation, or
the check reports failure (the CLI exits non-zero).  That is what makes a
collapsed-mode export an actual test of the surgery rather than "it loaded".

The report also carries the MoE evidence: the ``general.architecture`` KV and
the ``n_expert`` / ``n_expert_used`` lines printed at model load.  A file that
loads but shows ``n_expert = 0`` is a dense model and is reported as such.

This module never downloads anything; point ``bin_dir`` at a llama.cpp release
(``gguf_export.ensure_llamacpp`` can fetch one).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile

ARCH_RE = re.compile(r"general\.architecture\s+str\s*=\s*(\S+)")
ARCH_INFO_RE = re.compile(r"print_info:\s*arch\s*=\s*\"?([A-Za-z0-9_]+)\"?")
N_EXPERT_RE = re.compile(r"n_expert\s*=\s*(\d+)")
N_EXPERT_USED_RE = re.compile(r"n_expert_used\s*=\s*(\d+)")
KV_EXPERT_RE = re.compile(r"expert_count\s+\w+\s*=\s*(\d+)")
KV_EXPERT_USED_RE = re.compile(r"expert_used_count\s+\w+\s*=\s*(\d+)")
PPL_RE = re.compile(r"Final estimate:\s*PPL\s*=\s*([-+0-9.eE]+)\s*\+/-\s*([-+0-9.eE]+)")
PPL_ALT_RE = re.compile(r"\[\d+\]([-+0-9.eE]+)")

DEFAULT_CORPUS = (
    "The library was quiet in the early afternoon. Dust drifted through the "
    "shafts of light that fell between the tall shelves, and the only sound "
    "was the soft turning of pages at the far end of the reading room. A "
    "student had been sitting there for three hours, moving slowly through a "
    "book about rivers, and every so often she would stop and write a line in "
    "a small green notebook. Outside, the street was busy with bicycles and "
    "delivery vans, but the windows were thick and the noise arrived only as "
    "a distant murmur, like water behind a wall. The librarian walked between "
    "the tables with a cart of returned books, sliding each one back into its "
    "place with the care of someone who had done the work for many years. "
    "When the clock above the door struck four, the student closed her book, "
    "put on her coat, and left without hurrying, as though the afternoon had "
    "given her exactly what she had come for. The librarian watched her go, "
    "then turned back to the cart, humming quietly to herself, and the room "
    "settled again into its long, even silence, waiting for the next reader."
)


class GGUFCheckError(RuntimeError):
    pass


def find_binaries(bin_dir=None) -> dict:
    """Locate llama-cli / llama-perplexity from an explicit dir, env or PATH."""
    exe = ".exe" if os.name == "nt" else ""
    cands = []
    if bin_dir:
        cands.append(str(bin_dir))
    if os.environ.get("DENSE2MOE_LLAMACPP"):
        cands.append(os.environ["DENSE2MOE_LLAMACPP"])
    # a binary that gguf_export already fetched into its scratch dir
    try:
        from . import gguf_export

        found = gguf_export.find_bin_dir()
        if found:
            cands.append(found)
    except Exception:  # pragma: no cover - never block on the scratch probe
        pass
    for cand in cands:
        p = os.path.abspath(cand)
        if os.path.isfile(p):
            return {
                "bin_dir": os.path.dirname(p),
                "llama_cli": p,
                "llama_perplexity": os.path.join(
                    os.path.dirname(p), "llama-perplexity" + exe),
                "llama_completion": os.path.join(
                    os.path.dirname(p), "llama-completion" + exe),
            }
        if os.path.isdir(p):
            cli = os.path.join(p, "llama-cli" + exe)
            if os.path.isfile(cli):
                return {
                    "bin_dir": p, "llama_cli": cli,
                    "llama_perplexity": os.path.join(p, "llama-perplexity" + exe),
                    "llama_completion": os.path.join(p, "llama-completion" + exe),
                }
            for dirpath, _dirs, files in os.walk(p):
                if "llama-cli" + exe in files:
                    return {
                        "bin_dir": dirpath,
                        "llama_cli": os.path.join(dirpath, "llama-cli" + exe),
                        "llama_perplexity": os.path.join(
                            dirpath, "llama-perplexity" + exe),
                        "llama_completion": os.path.join(
                            dirpath, "llama-completion" + exe),
                    }
    cli = shutil.which("llama-cli")
    if cli:
        return {
            "bin_dir": os.path.dirname(cli), "llama_cli": cli,
            "llama_perplexity": shutil.which("llama-perplexity")
            or os.path.join(os.path.dirname(cli), "llama-perplexity" + exe),
            "llama_completion": shutil.which("llama-completion")
            or os.path.join(os.path.dirname(cli), "llama-completion" + exe),
        }
    raise GGUFCheckError(
        "llama-cli not found; pass bin_dir= or set DENSE2MOE_LLAMACPP to a "
        "llama.cpp bin directory"
    )


def _run(cmd, timeout=1800):
    return subprocess.run(
        [str(c) for c in cmd], timeout=timeout, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
    )


def _first(rx, text):
    m = rx.search(text or "")
    return m.group(1) if m else None


def parse_load_info(stderr: str) -> dict:
    """Extract arch / expert metadata from llama.cpp's model-loader log."""
    arch = _first(ARCH_RE, stderr) or _first(ARCH_INFO_RE, stderr)
    n_expert = _first(N_EXPERT_RE, stderr) or _first(KV_EXPERT_RE, stderr)
    n_used = _first(N_EXPERT_USED_RE, stderr) or _first(KV_EXPERT_USED_RE, stderr)
    return {
        "arch": arch,
        "n_expert": int(n_expert) if n_expert is not None else None,
        "n_expert_used": int(n_used) if n_used is not None else None,
        "arch_line": next(
            (ln.strip() for ln in (stderr or "").splitlines()
             if "general.architecture" in ln or "print_info: arch" in ln),
            None,
        ),
        "expert_line": next(
            (ln.strip() for ln in (stderr or "").splitlines()
             if re.search(r"n_expert\s*=", ln) or "expert_count" in ln),
            None,
        ),
    }


def parse_perplexity(stdout: str, stderr: str) -> float | None:
    for text in (stderr, stdout):
        m = PPL_RE.search(text or "")
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                pass
    return None


def ppl_check(measured, expected, tolerance=0.05) -> dict:
    """Compare a measured PPL against an expected value (pure, no binaries)."""
    tol = float(tolerance)
    if tolerance < 0:
        raise GGUFCheckError(f"--ppl-tol must be >= 0, got {tolerance}")
    if expected is None:
        return {"expected": None, "tolerance": tol, "measured": measured,
                "delta": None, "ok": True}
    expected = float(expected)
    if not expected > 0:
        raise GGUFCheckError(f"--expect-ppl must be > 0, got {expected}")
    finite = (measured is not None and measured == measured
              and abs(float(measured)) != float("inf"))
    if not finite:
        return {"expected": expected, "tolerance": tol, "measured": measured,
                "delta": None, "ok": False,
                "error": "perplexity did not produce a finite value"}
    delta = (float(measured) - expected) / expected
    return {"expected": expected, "tolerance": tol,
            "measured": float(measured), "delta": delta,
            "ok": abs(delta) <= tol}


def _run_generation(exe, gguf, prompt, n_predict, timeout, extra, mode,
                    verbose=False):
    cmd = [exe, "-m", str(gguf), "-p", str(prompt), "-n", str(int(n_predict))]
    if mode == "completion":
        # llama-completion: raw text, no conversation, no prompt echo
        cmd.extend(["-no-cnv", "--no-display-prompt"])
    else:
        # llama-cli fallback: keep it out of the chat path and out of the echo
        cmd.extend(["--no-display-prompt", "--no-jinja"])
    if verbose:
        cmd.append("--verbose")
    if extra:
        cmd.extend(extra)
    proc = _run(cmd, timeout=timeout)
    out = proc.stdout or ""
    err = proc.stderr or ""
    idx = out.rfind(str(prompt))
    generated = out[idx + len(prompt):] if idx >= 0 else out
    lowered = (err + "\n" + out).lower()
    ok = (proc.returncode == 0
          and "error" not in lowered
          and "failed to" not in lowered)
    return {
        "exit_code": proc.returncode,
        "command": cmd,
        "prompt": prompt,
        "generated": generated.strip(),
        "raw_stdout": out.strip(),
        "stdout": out,
        "stderr": err,
        "ok": ok,
        "binary": os.path.basename(exe),
        **{k: v for k, v in parse_load_info(err).items()
           if k in ("arch", "n_expert", "n_expert_used", "arch_line", "expert_line")},
    }


def generate(gguf, bin_dir=None, *, prompt="hello", n_predict=4, timeout=900,
             extra=None, verbose=False) -> dict:
    """Generate raw text with llama-completion; llama-cli only as a fallback."""
    bins = find_binaries(bin_dir)
    comp = bins.get("llama_completion")
    if comp and os.path.isfile(comp):
        res = _run_generation(comp, gguf, prompt, n_predict, timeout, extra,
                              mode="completion", verbose=verbose)
        if res["ok"] or not os.path.isfile(bins["llama_cli"]):
            return res
        alt = _run_generation(bins["llama_cli"], gguf, prompt, n_predict, timeout,
                              extra, mode="cli", verbose=verbose)
        alt["fallback_from"] = os.path.basename(comp)
        if alt.get("arch") is None:
            alt["arch"] = res.get("arch")
        return alt
    res = _run_generation(bins["llama_cli"], gguf, prompt, n_predict, timeout,
                          extra, mode="cli", verbose=verbose)
    res["no_completion_binary"] = True
    return res


def perplexity(gguf, corpus, bin_dir=None, *, ctx=128, chunks=None, timeout=3600,
               extra=None, verbose=False) -> dict:
    bins = find_binaries(bin_dir)
    cmd = [bins["llama_perplexity"], "-m", str(gguf), "-f", str(corpus),
           "-c", str(int(ctx))]
    if chunks:
        cmd.extend(["--chunks", str(int(chunks))])
    if verbose:
        cmd.append("--verbose")
    if extra:
        cmd.extend(extra)
    proc = _run(cmd, timeout=timeout)
    ppl = parse_perplexity(proc.stdout or "", proc.stderr or "")
    err_line = next(
        (ln.strip() for ln in (proc.stderr or "").splitlines()
         if " E perplexity:" in ln or "E perplexity:" in ln), None)
    return {
        "exit_code": proc.returncode,
        "command": cmd,
        "ppl": ppl,
        "error": err_line,
        "ok": proc.returncode == 0 and ppl is not None and ppl == ppl
        and abs(ppl) != float("inf"),
        "stdout": proc.stdout or "",
        "stderr": proc.stderr or "",
        **{k: v for k, v in parse_load_info(proc.stderr or "").items()
           if k in ("arch", "n_expert", "n_expert_used", "arch_line", "expert_line")},
    }


def _version(bins) -> str | None:
    try:
        proc = _run([bins["llama_cli"], "--version"], timeout=120)
    except Exception:
        return None
    for line in (proc.stdout or "").splitlines() + (proc.stderr or "").splitlines():
        if "version:" in line:
            return line.strip()
    return None


def check(gguf, bin_dir=None, *, prompt="hello", n_predict=4, corpus=None,
          ctx=128, chunks=None, timeout=1800, expect_ppl=None,
          ppl_tol=0.05) -> dict:
    """Run generation + perplexity on `gguf` and return a machine-readable report.

    ``expect_ppl`` (absolute PPL) plus ``ppl_tol`` (relative tolerance) turns the
    run into a regression test: the result carries ``ppl_check`` and the CLI
    exits non-zero when the value drifts outside the tolerance.
    """
    gguf = os.path.abspath(str(gguf))
    if not os.path.isfile(gguf):
        raise GGUFCheckError(f"{gguf}: no such file")
    bins = find_binaries(bin_dir)
    if not os.path.isfile(bins["llama_perplexity"]):
        raise GGUFCheckError(
            f"{bins['llama_perplexity']} not found next to llama-cli; "
            "llama-perplexity is required for the PPL check"
        )

    own_corpus = False
    if corpus is None:
        fd, corpus = tempfile.mkstemp(prefix="dense2moe-ppl-", suffix=".txt")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            # llama-perplexity wants >= 2*ctx tokens; three paragraphs is ~600
            f.write("\n".join([DEFAULT_CORPUS] * 3) + "\n")
        own_corpus = True

    try:
        gen = generate(gguf, bins["bin_dir"], prompt=prompt,
                       n_predict=n_predict, timeout=timeout, verbose=True)
        ppl = perplexity(gguf, corpus, bins["bin_dir"], ctx=ctx, chunks=chunks,
                         timeout=timeout, verbose=True)
    finally:
        if own_corpus:
            try:
                os.remove(corpus)
            except OSError:
                pass

    arch = gen.get("arch") or ppl.get("arch")
    n_expert = gen.get("n_expert") if gen.get("n_expert") is not None \
        else ppl.get("n_expert")
    n_used = gen.get("n_expert_used") if gen.get("n_expert_used") is not None \
        else ppl.get("n_expert_used")
    moe = bool(n_expert and n_expert > 1)
    ok = bool(gen["ok"] and ppl["ok"])
    measured = ppl.get("ppl")
    assert_result = ppl_check(measured, expect_ppl, ppl_tol)
    return {
        "ok": ok,
        "ppl_check": assert_result,
        "gguf": gguf,
        "size": os.path.getsize(gguf),
        "bin_dir": bins["bin_dir"],
        "version": _version(bins),
        "arch": arch,
        "n_expert": n_expert,
        "n_expert_used": n_used,
        "moe": moe,
        "arch_line": gen.get("arch_line") or ppl.get("arch_line"),
        "expert_line": gen.get("expert_line") or ppl.get("expert_line"),
        "generation": {
            "ok": gen["ok"], "exit_code": gen["exit_code"],
            "prompt": gen["prompt"], "text": gen["generated"],
            "command": gen["command"], "binary": gen.get("binary"),
        },
        "perplexity": {
            "ok": ppl["ok"], "exit_code": ppl["exit_code"], "ppl": ppl["ppl"],
            "ctx": ctx, "command": ppl["command"], "error": ppl.get("error"),
        },
        "commands": [gen["command"], ppl["command"]],
        "stderr_tail": "\n".join(
            [ln for ln in (gen["stderr"] or ppl["stderr"] or "").splitlines()
             if ln.strip()][-15:]
        ),
    }


def format_report(rep: dict) -> str:
    ppl = rep["perplexity"]["ppl"]
    ppl_s = f"{ppl:.4f}" if isinstance(ppl, float) else "n/a"
    ppl_check = rep.get("ppl_check") or {}
    lines = [
        f"GGUF check: {'PASS' if rep['ok'] else 'FAIL'}  "
        f"({rep['size'] / 1048576:.2f} MiB)  {rep['gguf']}",
        f"  llama.cpp {rep.get('version') or 'version unknown'}",
        f"  arch {rep.get('arch')!r}  n_expert {rep.get('n_expert')}  "
        f"n_expert_used {rep.get('n_expert_used')}  "
        f"MoE {'yes' if rep.get('moe') else 'no'}",
        f"  generation ({rep['generation'].get('binary') or 'llama-completion'}): "
        f"exit {rep['generation']['exit_code']} "
        f"-> {rep['generation']['text'][:120]!r}",
        f"  perplexity: exit {rep['perplexity']['exit_code']} "
        f"ctx {rep['perplexity']['ctx']} -> {ppl_s}",
    ]
    if ppl_check.get("expected") is not None:
        delta = ppl_check.get("delta")
        delta_s = f"{100 * delta:+.2f}%" if isinstance(delta, float) else "n/a"
        lines.append(
            f"  expected PPL {ppl_check['expected']:.4f} "
            f"+/- {100 * ppl_check['tolerance']:.1f}% -> {delta_s}  "
            f"{'OK' if ppl_check.get('ok') else 'DRIFT'}")
    for cmd in rep["commands"]:
        lines.append("  [cmd] " + subprocess.list2cmdline([str(c) for c in cmd]))
    if rep.get("arch_line"):
        lines.append("  [log] " + rep["arch_line"])
    if rep.get("expert_line"):
        lines.append("  [log] " + rep["expert_line"])
    if not rep["perplexity"]["ok"] and rep["perplexity"].get("error"):
        lines.append("  [ppl error] " + rep["perplexity"]["error"])
    return "\n".join(lines)
