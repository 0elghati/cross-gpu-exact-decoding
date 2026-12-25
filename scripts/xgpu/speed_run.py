"""Times NVCR 1080p decoding on the campaign's streams (run on the RTX 4070).

  PYTHONPATH=<campaign package>/scripts/xgpu speed_run.py OUT --package <campaign package> --nvcr BIN \
      --rt-bundle DIR --uf-bundle DIR --lock FILE [--sequences kimono --qps 21 --repeats 1]

Rules, fixed before the first timed run of the full matrix (quality was added later and changes nothing timed):
- fx decodes the campaign's own RTX 4070 streams. Native streams are re-encoded with the timed version, because native
  streams only decode with the engines that wrote them. Same sequences, QPs, frame counts and single I frame.
- verify: each fx stream is decoded to a file once and compared with the campaign's reference decode (all frames
  written, no leftover bytes, frame 0 identical per plane; identical P frames and the PSNR-Y change are reported).
- quality, after the timed runs: fx streams are encoded with the timed version too, and each of its 80 streams is decoded to a
  file once. The pooled PSNR per plane (SSE pooled over the sequence, as in the campaign's rd.json) gives the rate of fx
  against native within that version, since both kinds of streams changed after 1.7.0.
- encode, verify and quality are not timed and run two at a time (three native DCVC-UF encodes exceed 12 GB); timed runs are strictly one at a time.
- time: 3 passes over all streams, native and fx alternating, output to /dev/null. The CLI's codec time leaves out the
  writing of pictures, and since 1.9.2 the GPU works ahead meanwhile; with /dev/null nothing is left out.
- A timed run is disturbed, and is repeated, only if another process used the GPU or other processes used more than one
  CPU core on average. Each timed run first waits for a quiet machine (CI builds run there). Every run stays in runs.jsonl.
"""

import argparse
import fcntl
import json
import math
import os
import re
import resource
import statistics
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matrix
import run
import yuv


def steady(text):
    """Frames and codec seconds after the first output, as the CLI prints them."""
    n, sec = re.search(r"next (\d+) frame\(s\) ([\d.]+) s", text).groups()
    return int(n), float(sec)


assert steady("First output after 0.165 s (includes model loading); next 299 frame(s) 0.909 s (328.831 fps)") == (299, 0.909)


def smi(query, what="gpu"):
    out = subprocess.run(["nvidia-smi", f"--query-{what}={query}", "--format=csv,noheader"], capture_output=True, text=True)
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def busy_seconds():
    f = [int(x) for x in Path("/proc/stat").read_text().split("\n")[0].split()[1:9]]
    return (sum(f) - f[3] - f[4]) / os.sysconf("SC_CLK_TCK")  # all but idle and iowait


def busy_cores():
    before = busy_seconds()
    time.sleep(0.3)
    return (busy_seconds() - before) / 0.3


def children_seconds():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def watched(argv):
    """Runs argv alone on the GPU as far as we can see; returns its record and who else was active."""
    foreign, stop = set(), threading.Event()
    busy, own, start = busy_seconds(), children_seconds(), time.monotonic()
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")

    def watch():
        while not stop.is_set():
            foreign.update(p for p in smi("pid,process_name", "compute-apps") if int(p.split(",")[0]) != proc.pid)
            stop.wait(2)

    thread = threading.Thread(target=watch)
    thread.start()
    try:
        text = proc.communicate(timeout=600)[0]
    except subprocess.TimeoutExpired:
        proc.kill()
        text = proc.communicate()[0]
    wall = time.monotonic() - start
    state = smi("clocks.sm,temperature.gpu,power.draw,clocks_event_reasons.active")
    stop.set()
    thread.join()
    others = max(0.0, (busy_seconds() - busy) - (children_seconds() - own)) / wall
    return {"exit": proc.returncode, "wall_seconds": round(wall, 3), "stderr_tail": text[-run.TAIL:], "gpu_after": state,
            "other_gpu_processes": sorted(foreign), "other_cpu_cores": round(others, 2),
            "disturbed": bool(foreign) or others > 1.0}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    for name in ("package", "nvcr", "rt-bundle", "uf-bundle", "lock"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--sequences", default="basketballdrive,honeybee,jockey,kimono,readysteadygo")
    p.add_argument("--qps", default="0,21,42,63")
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()

    bundles = a.out / "bundles"
    bundles.mkdir(parents=True, exist_ok=True)
    for codec, target in (("dcvc-rt", a.rt_bundle), ("dcvc-uf", a.uf_bundle)):
        if not (bundles / f"{codec}-1080p").exists():
            (bundles / f"{codec}-1080p").symlink_to(target.resolve())
    run.record_gpu(a.out, "rtx4070")
    (a.out / "meta.json").write_text(json.dumps({
        "version": subprocess.run([a.nvcr, "--version"], capture_output=True, text=True).stdout.strip(),
        "nvcr_sha256": run.file_sha256(a.nvcr),
        "bundles": {c: {"bundle": b.name, "engine_manifest_sha256": run.file_sha256(b / "engine_manifest.json"),
                        "fp16_pack_sha256": run.file_sha256(next(b.glob("*.fp16")))}
                    for c, b in (("dcvc-rt", a.rt_bundle), ("dcvc-uf", a.uf_bundle))},
        "gpu": smi("name,driver_version,power.limit,persistence_mode"), "kernel": os.uname().release,
        "cpu": re.search(r"model name\s*: (.*)", Path("/proc/cpuinfo").read_text())[1]}, indent=1) + "\n")

    records = a.out / "runs.jsonl"
    done = {(r["kind"], r["stream"], r["repeat"]) for r in run.load_jsonl(records) if r["exit"] == 0 and not r.get("disturbed")}
    lock = a.lock.open()

    def record(kind, stream, repeat, work):
        """Runs work() under the shared GPU lock until it is undisturbed; gives up after 20 tries."""
        for _ in range(20):
            if (kind, stream, repeat) in done:
                return
            while busy_cores() > 1.0:  # before taking the lock, so that others can use the GPU meanwhile
                time.sleep(5)
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                while smi("pid", "compute-apps"):  # a job that does not use the lock
                    time.sleep(1)
                r = {"kind": kind, "stream": stream, "repeat": repeat, "utc": time.strftime("%FT%TZ", time.gmtime()), **work()}
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
            run.append_jsonl(records, r)
            print(kind, stream, repeat, "exit", r["exit"], "disturbed" if r.get("disturbed") else "",
                  "%.1f fps" % (lambda n, s: n / s)(*steady(r["stderr_tail"])) if kind == "time" and r["exit"] == 0 else "", flush=True)
            if r["exit"] != 0:
                raise SystemExit(f"{kind} {stream}: exit {r['exit']}\n{r['stderr_tail']}")
            if not r.get("disturbed"):
                done.add((kind, stream, repeat))
        raise SystemExit(f"{kind} {stream}: disturbed 20 times")

    def untimed(jobs):
        """Runs (kind, stream, work) jobs two at a time, under the shared GPU lock."""
        jobs = [j for j in jobs if (j[0], j[1], 1) not in done]
        with ThreadPoolExecutor(2) as pool:
            for i in range(0, len(jobs), 2):
                fcntl.flock(lock, fcntl.LOCK_EX)
                try:
                    results = list(pool.map(lambda j: j[2](), jobs[i:i + 2]))
                finally:
                    fcntl.flock(lock, fcntl.LOCK_UN)
                for (kind, stream, _), r in zip(jobs[i:i + 2], results):
                    run.append_jsonl(records, {"kind": kind, "stream": stream, "repeat": 1, "utc": time.strftime("%FT%TZ", time.gmtime()), **r})
                    print(kind, stream, "exit", r["exit"], flush=True)
                    if r["exit"] != 0:
                        raise SystemExit(r["stderr_tail"])

    seqs = [s for s in matrix.SEQUENCES if s.name in a.sequences.split(",")]
    cells = [(c, s, int(q)) for c in matrix.CODECS for s in seqs for q in a.qps.split(",")]

    def encode(codec, numerics, seq, qp):
        r = run.encode_stream(a.nvcr, bundles, seq, codec, numerics, qp, a.out, "rtx4070")
        return {"exit": r["encode"]["exit"], "stderr_tail": r["encode"]["stderr_tail"], "bytes": r["bytes"],
                "stream_sha256": r["stream_sha256"], "source_sha256": r["source_sha256"], "frames": r["frames"]}

    def verify(codec, seq, stream, root, ref=None):
        out = Path("/dev/shm") / f"nvcr-speed-193-{stream.replace('/', '-')}.yuv"
        try:
            code, _, tail = run._run(run.decode_argv(a.nvcr, bundles / f"{codec}-1080p", codec, root / "streams" / f"{stream}.nvcr", out))
            written, leftover = yuv.count_frames(out, seq.width, seq.height)
            hashes = yuv.plane_hashes(out, seq.width, seq.height) if ref else None
            psnr = yuv.psnr(out, seq.path, seq.width, seq.height)
        finally:
            out.unlink(missing_ok=True)
        r = {"exit": code, "stderr_tail": tail, "frames_written": written, "frames": seq.frames, "leftover_bytes": leftover}
        if not ref:
            return {**r, "pooled_psnr": [-10 * math.log10(statistics.fmean(10 ** (-f[p] / 10) for f in psnr)) for p in range(3)]}
        return {**r,
                "frame0_identical": hashes[0] == ref["plane_hashes"][0], "p_total": seq.frames - 1,
                "p_identical": sum(x == y for x, y in zip(hashes[1:], ref["plane_hashes"][1:])),
                "psnr_y_max_change": max(abs(x[0] - y[0]) for x, y in zip(psnr, ref["psnr"]))}

    untimed([("encode", matrix.stream_id(c, "native", s, q), lambda c=c, s=s, q=q: encode(c, "native", s, q)) for c, s, q in cells])
    refs = {r["stream"]: r for r in run.load_jsonl(a.package / "decodes.jsonl") if r["repeat"] == 1 and "/nvcr.fx.v1/" in r["stream"]}
    fx = [(matrix.stream_id(c, "nvcr.fx.v1", s, q), c, s) for c, s, q in cells]
    untimed([("verify", i, lambda i=i, c=c, s=s: verify(c, s, i, a.package, refs[i])) for i, c, s in fx])
    for repeat in range(1, a.repeats + 1):
        for codec, seq, qp in cells:
            for numerics, root in (("native", a.out), ("nvcr.fx.v1", a.package)):
                stream = matrix.stream_id(codec, numerics, seq, qp)
                record("time", stream, repeat, lambda: watched(run.decode_argv(
                    a.nvcr, bundles / f"{codec}-1080p", codec, root / "streams" / f"{stream}.nvcr", Path("/dev/null"))))
    untimed([("encode", i, lambda c=c, s=s, q=q: encode(c, "nvcr.fx.v1", s, q)) for (i, _, _), (c, s, q) in zip(fx, cells)])
    untimed([("quality", i, lambda i=i, c=c, s=s: verify(c, s, i, a.out))
             for c, s, q in cells for i in (matrix.stream_id(c, n, s, q) for n in ("native", "nvcr.fx.v1"))])
    print("done", flush=True)


if __name__ == "__main__":
    main()
