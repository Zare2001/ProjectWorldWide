"""CPU-only fault tests for the blob transport at the sizes of a 9B-32B model.

    python3 tests/test_transport_scale.py

A real blob store over HTTP on 127.0.0.1 (ports 29700-29799, PWW_TEST_PORT_BASE to
move them), driven by the production `BlobClient`. What is covered, and why each
exists:

  digest     the chunked digest is what both ends say it is, whatever the thread count
  publish    a published blob has its digest before it has a name; a blob the store was
             not told about is hashed once, in the background, behind requests that
             return at once -- including one of 9 GiB -- and never again after a restart
  upload     a client killed mid-part, a store killed mid-upload, a part damaged on the
             way, two writers of one part: each resumes or repeats that part only, and
             nothing is visible before the commit
  download   the same for a killed client, a failed attempt and a damaged part
  admission  uploads leave the next merge its room, and say so when refused
  liveness   a peer that vanishes frees its thread; one that is merely slow is left alone
  cache      replicas hard-link one download, and a live lock is not taken for a dead one
  timeouts   the round's allowance follows the blob size and the measured rate
  compat     the client and store of one version back still work against these

Scratch files go under PWW_TEST_TMPDIR (or PWW_SCRATCH, or the system temp directory).
The large blobs are sparse, so the 9 GiB check needs no disk, only a few seconds of
hashing.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Hashing threads for this process and the ones it starts: the checks are about
# behaviour, and the machine they run on is usually busy with something else.
os.environ.setdefault("PWW_HASH_THREADS", "4")

PASSED, FAILED, SKIPPED = [], [], []


class Skip(Exception):
    pass


def check(name: str, timeout: int = 60):
    def decorator(fn):
        def on_timeout(signum, frame):
            raise TimeoutError(f"exceeded {timeout}s")

        previous = signal.signal(signal.SIGALRM, on_timeout)
        signal.alarm(timeout)
        try:
            fn()
            PASSED.append(name)
            print(f"  PASS  {name}")
        except Skip as exc:
            SKIPPED.append(name)
            print(f"  SKIP  {name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            FAILED.append((name, exc))
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous)
        return fn

    return decorator


from pww import blobhash  # noqa: E402
from pww import delta as delta_mod  # noqa: E402
from pww import fedproto as proto  # noqa: E402
from pww.central import blobstore as store_mod  # noqa: E402
from pww.central.blobstore import BlobStore, make_server  # noqa: E402
from pww.delta import BlobClient, BlobTransportError  # noqa: E402

MIB = 1 << 20
PORT_BASE = int(os.environ.get("PWW_TEST_PORT_BASE", "29700"))
_next_port = [PORT_BASE]
BASELINE = Path(os.environ.get(
    "PWW_BASELINE_TREE", "/data/thomasistriplet/zpalanciya/pww-sparse-baseline"))


def scratch() -> tempfile.TemporaryDirectory:
    base = os.environ.get("PWW_TEST_TMPDIR") or os.environ.get("PWW_SCRATCH")
    if base and Path(base).is_dir():
        return tempfile.TemporaryDirectory(dir=base)
    return tempfile.TemporaryDirectory()


def free_port() -> int:
    """The next port in the test range nobody is listening on."""
    for _ in range(100):
        port = _next_port[0]
        _next_port[0] = PORT_BASE + (port + 1 - PORT_BASE) % 100
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("no free port in the test range")


class Server:
    """A blob store in this process, for the duration of a `with`."""

    def __init__(self, root: Path, **options):
        self.store = BlobStore(root, hash_threads=4)
        options.setdefault("min_free", MIB)
        self.port = free_port()
        self.httpd = make_server(self.store, host="127.0.0.1", port=self.port, **options)
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        # How many connections this server is serving right now.
        self.active = 0
        self._count = threading.Lock()
        finish = self.httpd.finish_request

        def finish_request(request, client_address):
            with self._count:
                self.active += 1
            try:
                finish(request, client_address)
            finally:
                with self._count:
                    self.active -= 1

        self.httpd.finish_request = finish_request

    def __enter__(self) -> "Server":
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


class ServerProcess:
    """A blob store in a process of its own, so it can be killed."""

    def __init__(self, root: Path, *, tree: Path = ROOT, port: int | None = None,
                 token: str = ""):
        self.root, self.tree, self.token = root, tree, token
        self.port = port or free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.process: subprocess.Popen | None = None

    def start(self) -> "ServerProcess":
        env = dict(os.environ, PYTHONPATH=str(self.tree / "src"), DARL_TOKEN=self.token)
        self.process = subprocess.Popen(
            [sys.executable, "-P", "-m", "pww.central.blobstore", "--host", "127.0.0.1",
             "--port", str(self.port), "--root", str(self.root), "--min-free-bytes",
             str(MIB)],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(200):
            try:
                urllib.request.urlopen(f"{self.url}/health", timeout=2).read()
                return self
            except OSError:
                time.sleep(0.05)
        raise RuntimeError("the blob store process did not come up")

    def kill(self) -> None:
        if self.process is not None:
            self.process.kill()
            self.process.wait(10)
            self.process = None

    def usage(self) -> dict:
        request = urllib.request.Request(
            f"{self.url}/usage", headers={"X-DARL-Token": self.token})
        with urllib.request.urlopen(request, timeout=10) as response:
            return json.loads(response.read())


@contextlib.contextmanager
def small_parts(size: int = MIB):
    """Parts of `size` instead of 64 MiB, so a few megabytes are many parts."""
    saved = (blobhash.PART_SIZE, store_mod.INLINE_HASH_MAX)
    blobhash.PART_SIZE = size
    try:
        yield
    finally:
        blobhash.PART_SIZE, store_mod.INLINE_HASH_MAX = saved


@contextlib.contextmanager
def tap(send=None, recv=None):
    """Put a hook on every data connection of the client.

    `send(path, data)` sees each block of an upload after it was hashed and returns
    what goes on the wire; `recv(range, view, count)` sees each block of a download
    before it is hashed and may change it in place. Either may sleep or raise.
    """
    original = delta_mod._Wire.request

    class Sock:
        def __init__(self, sock, path):
            self.sock, self.path = sock, path

        def sendall(self, data):
            self.sock.sendall(send(self.path, data))

    class Response:
        def __init__(self, response, span):
            self.response, self.span = response, span

        def readinto(self, view):
            count = self.response.readinto(view)
            if self.response.status == 206:
                recv(self.span, view, count)
            return count

        def __getattr__(self, name):
            return getattr(self.response, name)

    def request(self, method, path, headers, send_body=None):
        body = send_body
        if send_body is not None and send is not None:
            def body(sock):
                send_body(Sock(sock, path))
        response = original(self, method, path, headers, body)
        if recv is not None and method == "GET":
            return Response(response, headers.get("Range", ""))
        return response

    delta_mod._Wire.request = request
    try:
        yield
    finally:
        delta_mod._Wire.request = original


def payload(size: int, seed: int = 1) -> bytes:
    """`size` bytes in which no two megabytes are alike."""
    block = bytes((seed * 31 + i * 7) % 251 for i in range(4096))
    out = bytearray()
    index = 0
    while len(out) < size:
        out += index.to_bytes(8, "little") + block
        index += 1
    return bytes(out[:size])


def raw(url: str, method: str, path: str, body: bytes | None = None,
        headers: dict | None = None, timeout: float = 10.0):
    """One request with http.client. Returns (status, headers, body)."""
    host, port = url.split("//")[1].split(":")
    conn = http.client.HTTPConnection(host, int(port), timeout=timeout)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        response = conn.getresponse()
        return response.status, response.headers, response.read()
    finally:
        conn.close()


def begin(url: str, name: str, size: int, part_size: int = MIB, algo: str = "b2") -> dict:
    status, _, body = raw(url, "POST", f"/upload/{name}", json.dumps(
        {"size": size, "part_size": part_size, "algo": algo}).encode())
    assert status == 200, (status, body)
    return json.loads(body)


def part_digests(data: bytes, part_size: int = MIB, algo: str = "b2") -> list[str]:
    out = []
    for offset in range(0, len(data), part_size):
        hasher = blobhash.new_hasher(algo)
        hasher.update(data[offset:offset + part_size])
        out.append(blobhash.finish(hasher).hex())
    return out


def commit(url: str, name: str, data: bytes, parts: list[str], part_size: int = MIB,
           algo: str = "b2"):
    digest = blobhash.tree_digest(algo, len(data), part_size,
                                  [bytes.fromhex(p) for p in parts])
    return raw(url, "POST", f"/upload/{name}/commit", json.dumps(
        {"digest": digest, "parts": parts, "size": len(data)}).encode())


def part_bytes(indices, size: int, part_size: int = MIB) -> int:
    return sum(blobhash.part_span(i, size, part_size)[1] for i in indices)


def wait_for(condition, seconds: float, what: str) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out after {seconds}s waiting for {what}")


def journal_parts(root: Path, name: str) -> int:
    try:
        text = (root / ".uploads" / name / "journal").read_text()
    except OSError:
        return 0
    return sum(1 for line in text.split("\n")[:-1] if not line.endswith("-"))


# --- digest ---------------------------------------------------------------------


@check("the chunked digest is defined over part digests and does not depend on threads")
def _():
    import hashlib

    with scratch() as tmp:
        data = payload(5 * MIB + 12345)
        path = Path(tmp) / "f.bin"
        path.write_bytes(data)
        # Written out by hand from the definition, so a change to it fails here.
        parts = [hashlib.blake2b(data[o:o + MIB], digest_size=16).digest()
                 for o in range(0, len(data), MIB)]
        root = hashlib.blake2b(
            b"pww-tree\0" + len(data).to_bytes(8, "little") + MIB.to_bytes(8, "little")
            + b"".join(parts), digest_size=16).hexdigest()
        expected = f"b2-20-{root}"
        for threads in (1, 2, 6):
            got = blobhash.manifest_of(path, algo="b2", part_size=MIB, threads=threads)
            assert got.digest == expected and got.parts == tuple(parts), threads
        sha = blobhash.manifest_of(path, algo="s2", part_size=MIB)
        assert sha.digest.startswith("s2-20-")
        assert sha.parts[0] == hashlib.sha256(data[:MIB]).digest()[:16]
        # The digest names how it was made; the single-pass hash of older peers
        # cannot be mistaken for one.
        assert blobhash.parse_digest(expected) == ("b2", MIB)
        assert blobhash.parse_digest(blobhash.flat_hash(path)) is None
        assert blobhash.flat_hash(path) == hashlib.blake2b(data, digest_size=16).hexdigest()
        # Store and client agree, and a manifest that does not add up is refused.
        assert store_mod.content_hash(path) == delta_mod.content_hash(path)
        raw_manifest = got.to_dict()
        raw_manifest["parts"][2] = "00" * 16
        try:
            blobhash.Manifest.from_dict(raw_manifest)
            raise AssertionError("a manifest that contradicts its digest was accepted")
        except blobhash.DigestError:
            pass
        empty = Path(tmp) / "empty.bin"
        empty.write_bytes(b"")
        assert blobhash.manifest_of(empty, algo="b2").parts == ()


# --- publish ----------------------------------------------------------------------


@check("a published blob has its digest before it is visible, and keeps it over a restart")
def _():
    with scratch() as tmp, small_parts():
        root = Path(tmp)
        data = payload(6 * MIB + 5)
        (root / "state").mkdir()
        source = root / "state" / "global.pww"
        source.write_bytes(data)
        with Server(root / "blobs") as server:
            seen = []
            original = os.rename

            def rename(src, dst, *args, **kwargs):
                # The instant before the name exists: the digest must be on disk.
                if str(dst).endswith("t-global-r1.pww"):
                    seen.append(store_mod.sidecar_path(server.store.root,
                                                       "t-global-r1.pww").is_file())
                    seen.append(not Path(dst).exists())
                return original(src, dst, *args, **kwargs)

            os.rename = rename
            try:
                digest = store_mod.publish_blob(server.store.root, "t-global-r1.pww", source)
            finally:
                os.rename = original
            assert seen == [True, True], seen
            assert os.stat(source).st_ino == server.store.path("t-global-r1.pww").stat().st_ino
            status, headers, _ = raw(server.url, "HEAD", "/blob/t-global-r1.pww")
            assert status == 200 and headers["X-PWW-Tree-Digest"] == digest
            assert digest == blobhash.manifest_of(source).digest
            # A client one version back compares the single-pass digest.
            assert headers["X-PWW-Digest"] == blobhash.flat_hash(source)
            assert "X-PWW-Digest-Pending" not in headers
            assert server.store.hashes == 0, "the store hashed a blob it was given a digest for"
            client = BlobClient(server.url, retries=1, timeout=20)
            assert client.get("t-global-r1.pww", root / "site.pww") == len(data)
            assert (root / "site.pww").read_bytes() == data
            # Publishing again is a no-op, not a second hash or a second link.
            assert store_mod.publish_blob(server.store.root, "t-global-r1.pww", source) == digest
        again = BlobStore(root / "blobs")
        record, job = again.lookup("t-global-r1.pww")
        assert record is not None and job is None and record.manifest.digest == digest
        assert again.hashes == 0, "a restarted store hashed a blob it had a record for"
        # A record of another version of the file is not believed.
        target = again.path("t-global-r1.pww")
        os.unlink(target)
        target.write_bytes(payload(6 * MIB + 5, seed=9))
        assert again.digest("t-global-r1.pww") == blobhash.manifest_of(target).digest != digest
        assert again.hashes == 1


@check("a 9 GiB blob with no digest: requests return at once, one hash serves them all",
       timeout=240)
def _():
    with scratch() as tmp:
        root = Path(tmp)
        size = 9 << 30
        (root / "blobs").mkdir()
        blob = root / "blobs" / "big.pww"
        with open(blob, "wb") as out:                  # sparse: no disk, real hashing
            out.truncate(size)
            out.seek(5 << 30)
            out.write(b"not all zeros")
        with Server(root / "blobs") as server:
            replies, errors = [], []

            def first_request(method, path):
                try:
                    started = time.monotonic()
                    status, headers, body = raw(server.url, method, path, timeout=10)
                    replies.append((method, status, headers, body,
                                    time.monotonic() - started))
                except BaseException as exc:                      # noqa: BLE001
                    errors.append(exc)

            # Concurrent first requests, of both kinds. Before: each hashed the whole
            # blob in its own request thread, and the 15 s client gave up on all of
            # them and asked again.
            threads = [threading.Thread(target=first_request, args=args) for args in
                       [("HEAD", "/blob/big.pww"), ("HEAD", "/blob/big.pww"),
                        ("GET", "/parts/big.pww"), ("GET", "/parts/big.pww")]]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            assert not errors, errors
            for method, status, headers, body, took in replies:
                assert took < 2.0, f"{method} waited {took:.1f}s on a hash"
                if method == "HEAD":
                    assert status == 200 and int(headers["Content-Length"]) == size
                    assert "X-PWW-Digest-Pending" in headers
                    assert "X-PWW-Tree-Digest" not in headers
                else:
                    assert status == 202 and json.loads(body)["pending"] is True
            assert server.store.hashes == 1, f"{server.store.hashes} hashes for one blob"
            # A ranged read is served while the hash runs.
            status, _, body = raw(server.url, "GET", "/blob/big.pww",
                                  headers={"Range": f"bytes={5 << 30}-{(5 << 30) + 12}"})
            assert status == 206 and body == b"not all zeros"

            # The client waits as long as the count advances, with its ordinary
            # request timeout, and gets the digest.
            client = BlobClient(server.url, retries=1, timeout=20)
            started = time.monotonic()
            manifest = client._manifest("big.pww")
            waited = time.monotonic() - started
            assert manifest.size == size and len(manifest.parts) == size // (64 * MIB)
            assert server.store.hashes == 1
            status, headers, _ = raw(server.url, "HEAD", "/blob/big.pww")
            assert headers["X-PWW-Tree-Digest"] == manifest.digest
            print(f"        (9 GiB hashed in the background in about {waited:.1f}s)")
        # After a restart the digest is read back, not computed.
        started = time.monotonic()
        again = BlobStore(root / "blobs")
        record, job = again.lookup("big.pww")
        assert record is not None and record.manifest.digest == manifest.digest
        assert again.hashes == 0 and time.monotonic() - started < 1.0

        # And when the aggregator publishes it, nobody waits at all.
        with Server(root / "published") as server:
            started = time.monotonic()
            digest = store_mod.publish_blob(server.store.root, "t-global-r2.pww", blob,
                                            threads=4)
            took = time.monotonic() - started
            status, headers, _ = raw(server.url, "HEAD", "/blob/t-global-r2.pww")
            assert headers["X-PWW-Tree-Digest"] == digest == manifest.digest
            assert server.store.hashes == 0
            print(f"        (publishing 9 GiB with its digest took {took:.1f}s on 4 threads)")


# --- upload -------------------------------------------------------------------------


@check("an upload is invisible until its commit, and a damaged part is refused by name")
def _():
    with scratch() as tmp:
        data = payload(3 * MIB + 100)
        parts = part_digests(data)
        with Server(Path(tmp) / "blobs") as server:
            reply = begin(server.url, "d.pww", len(data))
            assert reply["have"] == {} and reply["part_size"] == MIB
            for index in range(4):
                body = bytearray(data[index * MIB:(index + 1) * MIB])
                if index == 2:
                    body[17] ^= 0x40                      # damaged on the way
                status, _, answer = raw(server.url, "PUT", f"/upload/d.pww/{index}",
                                        bytes(body))
                assert status == 200, answer
                said = json.loads(answer)["digest"]
                # The store answers with what it received, so the sender sees it.
                assert (said == parts[index]) == (index != 2)
            # Every part is there and nothing is visible.
            assert not server.store.exists("d.pww")
            assert raw(server.url, "HEAD", "/blob/d.pww")[0] == 404
            assert raw(server.url, "GET", "/blob/d.pww")[0] == 404
            assert server.store.usage()["blobs"] == 0
            status, _, answer = commit(server.url, "d.pww", data, parts)
            assert status == 409 and json.loads(answer)["parts"] == [2], answer
            assert not server.store.exists("d.pww")
            # That part alone, again; then the commit goes through.
            assert raw(server.url, "PUT", "/upload/d.pww/2", data[2 * MIB:3 * MIB])[0] == 200
            status, _, answer = commit(server.url, "d.pww", data, parts)
            assert status == 201, answer
            assert server.store.path("d.pww").read_bytes() == data
            assert not (server.store.uploads / "d.pww").exists()
            # A commit whose answer was lost is sent again and is not an error.
            assert commit(server.url, "d.pww", data, parts)[0] == 201
            # A commit whose digest does not follow from its parts is refused.
            begin(server.url, "e.pww", MIB)
            raw(server.url, "PUT", "/upload/e.pww/0", data[:MIB])
            status, _, answer = raw(server.url, "POST", "/upload/e.pww/commit", json.dumps(
                {"digest": "b2-20-" + "00" * 16, "parts": parts[:1]}).encode())
            assert status == 500 and "damaged" in answer.decode(), answer
            assert not server.store.exists("e.pww")
            # A part of the wrong length, or one that does not exist.
            assert raw(server.url, "PUT", "/upload/e.pww/0", b"short")[0] == 409
            assert raw(server.url, "PUT", "/upload/e.pww/7", data[:MIB])[0] == 409
            assert raw(server.url, "PUT", "/upload/nothing.pww/0", b"x")[0] == 409


@check("a part damaged in transit is sent again alone, by the client")
def _():
    with scratch() as tmp, small_parts():
        root = Path(tmp)
        data = payload(8 * MIB + 77)
        (root / "delta.pww").write_bytes(data)
        with Server(root / "blobs") as server:
            hit = []

            def send(path, block):
                if path.endswith("/5") and not hit:
                    hit.append(path)
                    block = bytearray(block)
                    block[1000] ^= 0x01
                return block

            client = BlobClient(server.url, retries=1, timeout=20, streams=3)
            with tap(send=send):
                assert client.put("d.pww", root / "delta.pww") == len(data)
            assert hit, "the fault was never injected"
            assert server.store.path("d.pww").read_bytes() == data
            # Nine parts and one repeat arrived: not a second upload.
            assert server.store.bytes_in == len(data) + MIB, server.store.bytes_in
            assert server.store.digest("d.pww") == delta_mod.content_hash(root / "delta.pww")

            # A part that never arrives intact ends the upload, and nothing is stored.
            def always(path, block):
                if path.endswith("/3"):
                    block = bytearray(block)
                    block[5] ^= 0x01
                return block

            bad = BlobClient(server.url, retries=1, timeout=20, streams=2)
            with tap(send=always):
                try:
                    bad.put("never.pww", root / "delta.pww")
                    raise AssertionError("an upload with a damaged part was accepted")
                except BlobTransportError as exc:
                    assert "damaged" in str(exc), exc
            assert not server.store.exists("never.pww")


CHILD = """
import os, sys, time
from pww import blobhash, delta
blobhash.PART_SIZE = 1 << 20
delta.NET_BLOCK = 1 << 18
original = delta._Wire.request

class Slow:
    def __init__(self, inner): self.inner = inner
    def sendall(self, data): time.sleep(0.03); self.inner.sendall(data)
    def readinto(self, view):
        time.sleep(0.03)
        return self.inner.readinto(view)
    def __getattr__(self, name): return getattr(self.inner, name)

def request(self, method, path, headers, send_body=None):
    body = None if send_body is None else (lambda sock: send_body(Slow(sock)))
    return Slow(original(self, method, path, headers, body))

delta._Wire.request = request
client = delta.BlobClient(sys.argv[2], streams=2, retries=1, timeout=20)
getattr(client, sys.argv[1])(sys.argv[3], sys.argv[4])
"""


def slow_child(action: str, url: str, name: str, path: Path) -> subprocess.Popen:
    """A client in a process of its own, moving a blob slowly enough to be killed."""
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    return subprocess.Popen([sys.executable, "-c", CHILD, action, url, name, str(path)],
                            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


@check("a client killed mid-part resumes: the store keeps its parts, the rest is sent once")
def _():
    with scratch() as tmp, small_parts():
        root = Path(tmp)
        data = payload(24 * MIB + 3)
        (root / "delta.pww").write_bytes(data)
        with Server(root / "blobs") as server:
            child = slow_child("put", server.url, "d.pww", root / "delta.pww")
            try:
                wait_for(lambda: journal_parts(server.store.root, "d.pww") >= 6, 30,
                         "six parts to arrive")
                wait_for(lambda: bool(server.store._uploads["d.pww"].owners), 10,
                         "a part to be in flight")
            finally:
                child.kill()
                child.wait(10)
            session = server.store._uploads["d.pww"]
            wait_for(lambda: not session.owners, 10, "the dead client's handlers to end")
            held = journal_parts(server.store.root, "d.pww")
            assert 6 <= held < 25, held
            assert not server.store.exists("d.pww"), "a partial upload became visible"
            before = server.store.bytes_in
            assert before == held * MIB, (before, held)

            # The site is requeued: a new process, the same file, no memory of the
            # first attempt. It learns what the store holds and sends the rest.
            client = BlobClient(server.url, retries=1, timeout=20, streams=2)
            assert client.put("d.pww", root / "delta.pww") == len(data)
            assert server.store.bytes_in - before == len(data) - held * MIB
            assert server.store.path("d.pww").read_bytes() == data
            assert server.store.digest("d.pww") == delta_mod.content_hash(root / "delta.pww")

            # The same name with other content is another upload, not a resume.
            other = payload(24 * MIB + 3, seed=5)
            child = slow_child("put", server.url, "x.pww", root / "delta.pww")
            try:
                wait_for(lambda: journal_parts(server.store.root, "x.pww") >= 4, 30,
                         "four parts to arrive")
            finally:
                child.kill()
                child.wait(10)
            (root / "other.pww").write_bytes(other)
            assert client.put("x.pww", root / "other.pww") == len(other)
            assert server.store.path("x.pww").read_bytes() == other


@check("a blob store killed mid-upload keeps the parts; the upload continues after restart")
def _():
    with scratch() as tmp, small_parts():
        root = Path(tmp)
        data = payload(24 * MIB + 9)
        (root / "delta.pww").write_bytes(data)
        token = secrets.token_hex(8)
        server = ServerProcess(root / "blobs", token=token).start()
        outcome = []
        try:
            client = BlobClient(server.url, token=token, retries=2, timeout=20,
                                streams=2, budget=60)
            client.backoff = 1.0

            def send(path, block):
                time.sleep(0.15)
                return block

            def upload():
                try:
                    with tap(send=send):
                        outcome.append(client.put("d.pww", root / "delta.pww"))
                except BaseException as exc:                      # noqa: BLE001
                    outcome.append(exc)

            thread = threading.Thread(target=upload)
            thread.start()
            wait_for(lambda: journal_parts(root / "blobs", "d.pww") >= 6, 30,
                     "six parts to arrive")
            server.kill()
            held = journal_parts(root / "blobs", "d.pww")
            assert (root / "blobs" / ".uploads" / "d.pww" / "data").stat().st_size == len(data)
            assert not (root / "blobs" / "d.pww").exists()
            time.sleep(1.5)                       # the client meets a dead port
            server.start()
            # Starting must not have cleared it: this is the upload worth keeping.
            assert journal_parts(root / "blobs", "d.pww") >= held
            thread.join(40)
            assert outcome == [len(data)], outcome
            assert (root / "blobs" / "d.pww").read_bytes() == data
            # The second process received what the first did not have, no more.
            assert server.usage()["bytes_in"] == len(data) - held * MIB, (
                server.usage()["bytes_in"], held)
            status, headers, _ = raw(server.url, "HEAD", "/blob/d.pww",
                                     headers={"X-DARL-Token": token})
            assert headers["X-PWW-Tree-Digest"] == delta_mod.content_hash(root / "delta.pww")
        finally:
            server.kill()


@check("a journal from before a reboot is not believed; idle uploads expire by age")
def _():
    with scratch() as tmp:
        root = Path(tmp)
        data = payload(3 * MIB)
        store = BlobStore(root / "blobs")
        session = store.open_upload("d.pww", len(data), MIB, "b2")
        import io

        for index in range(2):
            store.write_part(session, index, io.BytesIO(data[index * MIB:(index + 1) * MIB]), MIB)
        # A legacy single-PUT leftover is cleared at start; the part-wise upload is not.
        (store.tmp / "old.pww.1.2").write_bytes(b"p" * 10)
        again = BlobStore(root / "blobs")
        assert again.clear_incoming() == (1, 10)
        assert sorted(again.find_upload("d.pww").parts) == [0, 1]
        assert again.expire_uploads(3600) == (0, 0)

        # Same files, another boot: the pages may never have reached the disk.
        rebooted = BlobStore(root / "blobs")
        rebooted.boot = "another-boot"
        session = rebooted.find_upload("d.pww")
        assert session is not None and session.parts == {}
        assert session.data.stat().st_size == len(data)          # the room is kept

        # Nobody wrote for an hour: gone, with its space. One being written stays.
        old = time.time() - 7200
        for leaf in ("data", "journal", "meta.json"):
            os.utime(root / "blobs" / ".uploads" / "d.pww" / leaf, (old, old))
        busy = rebooted.open_upload("busy.pww", MIB, MIB, "b2")
        for leaf in ("data", "journal", "meta.json"):
            os.utime(busy.dir / leaf, (old, old))
        busy.owners[0] = object()
        removed, _ = rebooted.expire_uploads(3600)
        assert removed == 1 and not (root / "blobs" / ".uploads" / "d.pww").exists()
        assert busy.dir.exists()


@check("two writers of one part: the newer one wins and the older one stops")
def _():
    with scratch() as tmp:
        root = Path(tmp)
        old, new = payload(2 * MIB, seed=1), payload(2 * MIB, seed=2)
        with Server(root / "blobs") as server:
            begin(server.url, "d.pww", 2 * MIB)
            # A first sender stalls halfway through part 0 with its connection open.
            stalled = socket.create_connection(("127.0.0.1", server.port))
            stalled.sendall(b"PUT /upload/d.pww/0 HTTP/1.1\r\nHost: x\r\n"
                            b"Content-Length: %d\r\n\r\n" % MIB + old[:MIB // 2])
            session = server.store._uploads["d.pww"]
            wait_for(lambda: 0 in session.owners, 5, "the first writer to start")
            first_owner = session.owners[0]
            # The same site retries on a new connection, with what it has now.
            for index in range(2):
                status, _, _ = raw(server.url, "PUT", f"/upload/d.pww/{index}",
                                   new[index * MIB:(index + 1) * MIB])
                assert status == 200
            # The stalled one wakes up and sends the rest: refused, nothing written.
            stalled.sendall(old[MIB // 2:MIB])
            stalled.settimeout(5)
            answer = stalled.recv(65536)
            stalled.close()
            assert b" 409 " in answer.split(b"\r\n")[0], answer[:80]
            assert session.owners.get(0) is not first_owner
            status, _, answer = commit(server.url, "d.pww", new, part_digests(new))
            assert status == 201, answer
            assert server.store.path("d.pww").read_bytes() == new


# --- download -----------------------------------------------------------------------


@check("a download part damaged in transit is fetched again alone; a failed attempt resumes")
def _():
    with scratch() as tmp, small_parts():
        root = Path(tmp)
        data = payload(12 * MIB + 321)
        (root / "src.pww").write_bytes(data)
        with Server(root / "blobs") as server:
            BlobClient(server.url, retries=1, timeout=20).put("g.pww", root / "src.pww")
            hit = []

            def flip_once(span, view, count):
                if span.startswith(f"bytes={4 * MIB}-") and not hit:
                    hit.append(span)
                    view[10] ^= 0x80

            sent = server.store.bytes_out
            client = BlobClient(server.url, retries=1, timeout=20, streams=3)
            with tap(recv=flip_once):
                assert client.get("g.pww", root / "one.pww") == len(data)
            assert hit and (root / "one.pww").read_bytes() == data
            # Thirteen parts and one repeat left the store: not a second download.
            wait_for(lambda: server.store.bytes_out - sent == len(data) + MIB, 5,
                     f"one repeated part ({server.store.bytes_out - sent - len(data)})")
            assert not (root / "one.pww.part").exists()
            assert not (root / "one.pww.part.state").exists()

            # An attempt that dies after some parts: the retry fetches the others.
            # (Before: the staging file was reopened with O_TRUNC.)
            failed = []

            def die_once(span, view, count):
                if span.startswith(f"bytes={9 * MIB}-") and not failed:
                    failed.append(span)
                    raise ConnectionResetError("injected")

            sent = server.store.bytes_out
            client = BlobClient(server.url, retries=3, timeout=20, streams=1)
            client.backoff = 0.1
            with tap(recv=die_once):
                assert client.get("g.pww", root / "two.pww") == len(data)
            assert failed and (root / "two.pww").read_bytes() == data
            # Parts 0-8 once, part 9 partly and then again, 10-12 once.
            time.sleep(0.3)
            assert len(data) - MIB <= server.store.bytes_out - sent <= len(data) + MIB

            # The store's own copy is damaged in one part (same size and mtime, so
            # the store still vouches for the original): refused, nothing left as
            # the target.
            blob = server.store.path("g.pww")
            stat = blob.stat()
            damaged = bytearray(data)
            damaged[7 * MIB + 5] ^= 0x01
            blob.write_bytes(bytes(damaged))
            os.utime(blob, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            try:
                BlobClient(server.url, retries=2, timeout=20, streams=2).get(
                    "g.pww", root / "bad.pww")
                raise AssertionError("a damaged blob was accepted")
            except BlobTransportError as exc:
                assert "damaged" in str(exc) and "part 7" in str(exc), exc
            assert not (root / "bad.pww").exists()


@check("a client killed mid-download resumes from the parts it had, after checking them")
def _():
    with scratch() as tmp, small_parts():
        root = Path(tmp)
        data = payload(24 * MIB + 11)
        (root / "src.pww").write_bytes(data)
        with Server(root / "blobs") as server:
            BlobClient(server.url, retries=1, timeout=20).put("g.pww", root / "src.pww")
            target = root / "site" / "g.pww"
            target.parent.mkdir()
            state = Path(f"{target}.part.state")

            def done() -> list[int]:
                try:
                    return json.loads(state.read_text())["done"]
                except (OSError, ValueError):
                    return []

            child = slow_child("get", server.url, "g.pww", target)
            try:
                wait_for(lambda: len(done()) >= 8, 30, "eight parts to arrive")
            finally:
                child.kill()
                child.wait(10)
            held = done()
            assert not target.exists() and Path(f"{target}.part").exists()
            # One of the parts it claims did not survive (a page lost in a crash).
            with open(f"{target}.part", "r+b") as handle:
                handle.seek(held[0] * MIB + 99)
                handle.write(b"\xff\xfe")
            sent = server.store.bytes_out
            client = BlobClient(server.url, retries=1, timeout=20, streams=2)
            assert client.get("g.pww", target) == len(data)
            assert target.read_bytes() == data
            # Everything it did not have, plus the one part that failed its check.
            expected = len(data) - part_bytes(held[1:], len(data))
            wait_for(lambda: server.store.bytes_out - sent == expected, 5,
                     f"{expected} bytes fetched, not {server.store.bytes_out - sent}")
            assert not state.exists() and not Path(f"{target}.part").exists()


# --- admission ----------------------------------------------------------------------


@check("uploads leave the next merge its room, and the refusal says why")
def _():
    with scratch() as tmp, small_parts():
        root = Path(tmp)
        size = 256 * MIB
        big = root / "delta.pww"
        with open(big, "wb") as out:
            out.truncate(size)                           # sparse; never sent in full
        free = shutil.disk_usage(root).free
        if free < 4 * size:
            raise Skip(f"needs {4 * size >> 20} MiB free in {root}")
        # A volume with room for one and a half such uploads above the reserve.
        reserve = free - size - size // 2
        with Server(root / "blobs", merge_reserve=reserve) as server:
            health = json.loads(raw(server.url, "GET", "/health")[2])
            assert health["protocol"] == 2 and health["usage"]["reserve"] == reserve
            # The first is admitted and its space is taken at once...
            assert begin(server.url, "a.pww", size)["have"] == {}
            # ...so the second, which would have fitted the free space as it was
            # when both asked, is refused before a byte of it is sent.
            status, _, answer = raw(server.url, "POST", "/upload/b.pww", json.dumps(
                {"size": size, "part_size": MIB, "algo": "b2"}).encode())
            message = json.loads(answer)["error"]
            assert status == 507, (status, answer)
            assert "reserved for the next merge" in message and "b.pww" in message
            assert not (server.store.uploads / "b.pww").exists()
            # The client reports that reason, not a broken pipe.
            client = BlobClient(server.url, retries=1, timeout=20)
            try:
                client.put("b.pww", big)
                raise AssertionError("an upload into the merge's room was accepted")
            except BlobTransportError as exc:
                assert "507" in str(exc) and "reserved for the next merge" in str(exc), exc
            # The old single PUT is held to the same reserve.
            status, _, answer = raw(server.url, "PUT", "/blob/c.pww", b"x" * (2 * MIB),
                                    headers={"X-PWW-Digest": ""})
            assert status == 201                                    # small: fits
            request = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
            request.putrequest("PUT", "/blob/c2.pww")
            request.putheader("Content-Length", str(size))
            request.endheaders()
            response = request.getresponse()
            assert response.status == 507 and b"reserved" in response.read()
            request.close()
            # Rejoining the admitted upload needs no new room.
            assert begin(server.url, "a.pww", size)["have"] == {}
            # Abandoned uploads give their room back under pressure.
            old = time.time() - 2 * store_mod.PRESSURE_EXPIRY_S
            for leaf in ("data", "journal", "meta.json"):
                os.utime(server.store.uploads / "a.pww" / leaf, (old, old))
            assert begin(server.url, "b.pww", size)["have"] == {}
            assert not (server.store.uploads / "a.pww").exists()

        # Without an operator's number the store follows the aggregator's record.
        with Server(root / "blobs2") as server:
            assert json.loads(raw(server.url, "GET", "/health")[2])["usage"]["reserve"] == MIB
            store_mod.write_merge_reserve(server.store.root, free * 2, {"global": free})
            status, _, answer = raw(server.url, "POST", "/upload/d.pww", json.dumps(
                {"size": MIB, "part_size": MIB, "algo": "b2"}).encode())
            assert status == 507 and "next merge" in answer.decode()


@check("the aggregator publishes with digests, records the merge's size, prunes with care")
def _():
    import torch
    from pww.central.globalstate import GlobalState
    from pww.central.strategy import FedMom
    from pww.tensorio import write_state_dict

    with scratch() as tmp:
        root = Path(tmp)
        (root / "blobs").mkdir()
        state = GlobalState(root / "state", wire_dtype=torch.bfloat16,
                            global_delta_wire=True)
        torch.manual_seed(3)
        write_state_dict(root / "init.pww", {"w": torch.randn(64, 64),
                                             "norm": torch.ones(8)})
        state.initialise_from_file(root / "init.pww")
        strategy = FedMom(state=state, blob_root=root / "blobs", blob_url="http://vm:1",
                          run_id="t", keep_rounds=0)
        store = BlobStore(root / "blobs")
        strategy._publish_global(0)
        name = proto.global_blob("t", 0)
        record, job = store.lookup(name)
        assert record is not None and job is None and store.hashes == 0
        assert record.manifest.digest == store_mod.content_hash(state.publish_path)

        # What the next merge writes before it promotes anything: a new global and
        # a new momentum in the storage dtype, the wire copy, the int8 delta.
        recorded = json.loads((root / "blobs" / store_mod.RESERVE_FILE).read_text())
        g = state.global_path.stat().st_size
        wire = state.global_wire_path.stat().st_size
        assert recorded["detail"] == {"global": g, "momentum": g, "wire": wire,
                                      "global_delta": state.model_numel}, recorded
        assert store.merge_reserve() == recorded["merge_bytes"] == 2 * g + wire + state.model_numel

        # Pruning: the digest goes with the blob, and a model a site is still
        # downloading stays -- for a bounded number of rounds.
        for r in (1, 2, 3):
            (root / f"g{r}").write_bytes(payload(4096, seed=r))
            store_mod.publish_blob(root / "blobs", proto.global_blob("t", r), root / f"g{r}")
        store.note_read(proto.global_blob("t", 1))                  # being downloaded
        strategy._prune(3)
        left = sorted(p.name for p in (root / "blobs").iterdir() if not p.name.startswith("."))
        assert left == [proto.global_blob("t", 1), proto.global_blob("t", 3)], left
        assert not store_mod.sidecar_path(root / "blobs", proto.global_blob("t", 2)).exists()
        assert not store_mod.sidecar_path(root / "blobs", name).exists()
        strategy._prune(5)                                           # two rounds on
        left = sorted(p.name for p in (root / "blobs").iterdir() if not p.name.startswith("."))
        assert left == [], left


# --- liveness -----------------------------------------------------------------------


@check("a peer that vanishes frees its handler; a slow one that keeps moving is left alone")
def _():
    with scratch() as tmp, small_parts():
        root = Path(tmp)
        data = payload(64 * MIB)
        (root / "blobs").mkdir()
        (root / "src.pww").write_bytes(data[:4 * MIB])
        with Server(root / "blobs", io_timeout=1.0) as server:
            store_mod.publish_blob(server.store.root, "g.pww", root / "src.pww")
            begin(server.url, "d.pww", 4 * MIB)
            wait_for(lambda: server.active == 0, 5, "the store to be idle")

            # Upload: half a part, then silence, connection left open.
            silent = socket.create_connection(("127.0.0.1", server.port))
            silent.sendall(b"PUT /upload/d.pww/1 HTTP/1.1\r\nHost: x\r\n"
                           b"Content-Length: %d\r\n\r\n" % MIB + data[:MIB // 2])
            session = server.store._uploads["d.pww"]
            wait_for(lambda: 1 in session.owners, 5, "the part to start")
            started = time.monotonic()
            wait_for(lambda: 1 not in session.owners and server.active == 0, 10,
                     "the handler of a vanished uploader to end")
            assert 0.5 < time.monotonic() - started < 6.0
            assert 1 not in session.parts and journal_parts(server.store.root, "d.pww") == 0
            silent.close()

            # Idle kept-alive connection: closed too, instead of held for ever.
            quiet = socket.create_connection(("127.0.0.1", server.port))
            wait_for(lambda: server.active == 1, 5, "the connection to be taken")
            wait_for(lambda: server.active == 0, 10, "an idle connection to be dropped")
            quiet.close()

            # Download: a reader that asks for 64 MiB and never reads.
            big = root / "big.bin"
            big.write_bytes(data)
            store_mod.publish_blob(server.store.root, "big.pww", big)
            deaf = socket.socket()
            deaf.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
            deaf.connect(("127.0.0.1", server.port))
            deaf.sendall(b"GET /blob/big.pww HTTP/1.1\r\nHost: x\r\n\r\n")
            wait_for(lambda: server.active == 1, 5, "the download to start")
            wait_for(lambda: server.active == 0, 15,
                     "the handler of a reader that stopped reading to end")
            deaf.close()

            # A slow transfer whose every pause is shorter than the timeout runs
            # for several timeouts and completes: the limit is per operation.
            (root / "delta.pww").write_bytes(data[:3 * MIB])
            saved = delta_mod.NET_BLOCK
            delta_mod.NET_BLOCK = 1 << 18

            def crawl(path, block):
                time.sleep(0.3)
                return block

            try:
                client = BlobClient(server.url, retries=1, timeout=20, streams=1)
                started = time.monotonic()
                with tap(send=crawl):
                    assert client.put("slow.pww", root / "delta.pww") == 3 * MIB
                assert time.monotonic() - started > 3.0
            finally:
                delta_mod.NET_BLOCK = saved
            assert server.store.path("slow.pww").read_bytes() == data[:3 * MIB]
            # And the abandoned upload can still be finished by a client that is there.
            client = BlobClient(server.url, retries=1, timeout=20, streams=2)
            (root / "d.pww").write_bytes(data[:4 * MIB])
            assert client.put("d.pww", root / "d.pww") == 4 * MIB


@check("eight sites transfer at once: every blob arrives intact")
def _():
    with scratch() as tmp, small_parts():
        root = Path(tmp)
        with Server(root / "blobs") as server:
            (root / "g.bin").write_bytes(payload(6 * MIB + 1, seed=99))
            store_mod.publish_blob(server.store.root, "g.pww", root / "g.bin")
            errors = []

            def site(index: int) -> None:
                try:
                    data = payload(5 * MIB + index, seed=index)
                    source = root / f"delta{index}.pww"
                    source.write_bytes(data)
                    client = BlobClient(server.url, retries=1, timeout=30, streams=4)
                    client.get("g.pww", root / f"site{index}" / "g.pww")
                    client.put(f"delta{index}.pww", source)
                    assert (root / f"site{index}" / "g.pww").read_bytes() == \
                        (root / "g.bin").read_bytes()
                    assert server.store.path(f"delta{index}.pww").read_bytes() == data
                except BaseException as exc:                      # noqa: BLE001
                    errors.append(exc)

            threads = [threading.Thread(target=site, args=(i,)) for i in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(50)
            assert not errors, errors
            wait_for(lambda: server.store.puts == 8 and server.store.gets == 8, 5,
                     f"8 uploads and 8 downloads ({server.store.puts}, {server.store.gets})")


# --- shared cache -------------------------------------------------------------------


@contextlib.contextmanager
def blob_cache(path: Path, **env):
    names = {"PWW_BLOB_CACHE": str(path), **env}
    saved = {name: os.environ.get(name) for name in names}
    os.environ.update(names)
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@check("replicas hard-link the cached blob and do not hash it again")
def _():
    with scratch() as tmp, small_parts():
        root = Path(tmp)
        data = payload(5 * MIB + 3)
        (root / "g.bin").write_bytes(data)
        with Server(root / "blobs") as server:
            store_mod.publish_blob(server.store.root, "g.pww", root / "g.bin")
            cache = root / "cache"
            with blob_cache(cache):
                first = BlobClient(server.url, retries=1, timeout=20)
                assert first.get("g.pww", root / "a" / "g.pww") == len(data)
                assert server.store.gets == 1
                # From here on nothing is read, copied or hashed.
                forbidden = ("copy_verified", "flat_hash", "hash_parts", "manifest_of")
                saved = {name: getattr(blobhash, name) for name in forbidden}

                def refuse(*args, **kwargs):
                    raise AssertionError("a verified cache entry was hashed again")

                for name in forbidden:
                    setattr(blobhash, name, refuse)
                try:
                    second = BlobClient(server.url, retries=1, timeout=20)
                    assert second.get("g.pww", root / "b" / "g.pww") == len(data)
                finally:
                    for name, function in saved.items():
                        setattr(blobhash, name, function)
                assert server.store.gets == 1
                entry = next(p for p in cache.iterdir())
                assert (root / "a" / "g.pww").stat().st_ino == entry.stat().st_ino \
                    == (root / "b" / "g.pww").stat().st_ino
                assert (root / "b" / "g.pww").read_bytes() == data
                assert [p.name for p in cache.iterdir()] == [entry.name]

            # Where a link is not possible the copy is checked while it is made, and
            # a damaged entry is thrown out, not handed on.
            with blob_cache(cache, PWW_BLOB_CACHE_LINK="0"):
                third = BlobClient(server.url, retries=1, timeout=20)
                assert third.get("g.pww", root / "c" / "g.pww") == len(data)
                assert (root / "c" / "g.pww").stat().st_ino != entry.stat().st_ino
                assert (root / "c" / "g.pww").read_bytes() == data and server.store.gets == 1
                with open(entry, "r+b") as handle:
                    handle.seek(2 * MIB + 1)
                    handle.write(b"\x00\x01\x02")
                fourth = BlobClient(server.url, retries=1, timeout=20)
                assert fourth.get("g.pww", root / "d" / "g.pww") == len(data)
                assert (root / "d" / "g.pww").read_bytes() == data
                wait_for(lambda: server.store.gets == 2, 5, "the direct download")
                assert not entry.exists()


@check("a cache lock is alive while it is refreshed, dead when it is not; old entries go")
def _():
    saved = (delta_mod.SHARED_LOCK_DEAD_S, delta_mod.SHARED_LOCK_BEAT_S)
    delta_mod.SHARED_LOCK_DEAD_S, delta_mod.SHARED_LOCK_BEAT_S = 1.5, 0.2
    try:
        with scratch() as tmp, small_parts():
            root = Path(tmp)
            data = payload(3 * MIB)
            (root / "g.bin").write_bytes(data)
            with Server(root / "blobs") as server:
                digest = store_mod.publish_blob(server.store.root, "g.pww", root / "g.bin")
                cache = root / "cache"
                cache.mkdir()
                lock = cache / f"g.pww.{digest}.lock"
                entry = cache / f"g.pww.{digest}"

                # Another replica holds the lock for five dead-times, refreshing it,
                # then delivers. The waiter must still be waiting, not downloading.
                # (Before: any lock older than ten minutes was removed, holder or
                # not, and a 64 GB download takes longer than that.)
                lock.write_bytes(b"")
                stop = threading.Event()

                def holder():
                    for _ in range(25):
                        time.sleep(0.3)
                        os.utime(lock)
                    shutil.copyfile(root / "g.bin", f"{entry}.x")
                    os.replace(f"{entry}.x", entry)
                    lock.unlink()
                    stop.set()

                threading.Thread(target=holder, daemon=True).start()
                with blob_cache(cache):
                    client = BlobClient(server.url, retries=1, timeout=20)
                    started = time.monotonic()
                    assert client.get("g.pww", root / "a" / "g.pww") == len(data)
                    assert stop.is_set() and time.monotonic() - started > 5.0
                    assert server.store.gets == 0, "the waiter downloaded behind a live lock"
                    assert (root / "a" / "g.pww").read_bytes() == data

                    # A holder that died: its lock stops changing and is taken over.
                    entry.unlink()
                    lock.write_bytes(b"")
                    started = time.monotonic()
                    assert client.get("g.pww", root / "b" / "g.pww") == len(data)
                    assert 1.4 < time.monotonic() - started < 15.0
                    wait_for(lambda: server.store.gets == 1, 5, "one download")
                    assert not lock.exists()

                    # While this client downloads, its own lock keeps changing.
                    entry.unlink()
                    stamps = set()

                    def crawl(span, view, count):
                        time.sleep(0.2)
                        try:
                            stamps.add(lock.stat().st_mtime_ns)
                        except OSError:
                            pass

                    read_size = delta_mod.RANGED_READ
                    delta_mod.RANGED_READ = 1 << 18
                    try:
                        with tap(recv=crawl):
                            assert client.get("g.pww", root / "c" / "g.pww") == len(data)
                    finally:
                        delta_mod.RANGED_READ = read_size
                    assert len(stamps) >= 2, "the holder never refreshed its lock"

                    # Housekeeping: idle entries past the keep time, and all but the
                    # newest few, are removed; what is in use is not.
                    now = time.time()
                    for index in range(7):
                        stale = cache / f"old{index}.pww.b2-20-{'0' * 32}"
                        stale.write_bytes(b"x")
                        os.utime(stale, (now - 100 - index, now - 100 - index))
                    ancient = cache / f"ancient.pww.b2-20-{'1' * 32}"
                    ancient.write_bytes(b"x")
                    os.utime(ancient, (now - 4000, now - 4000))
                    os.utime(entry)
                    client._sweep_cache(cache)
                    names = sorted(p.name for p in cache.iterdir())
                    assert entry.name in names and ancient.name not in names
                    assert len(names) == delta_mod.SHARED_CACHE_KEEP_N, names
    finally:
        delta_mod.SHARED_LOCK_DEAD_S, delta_mod.SHARED_LOCK_BEAT_S = saved


# --- timeouts -----------------------------------------------------------------------


@check("the round's transfer allowance follows the blob size and the measured rate")
def _():
    from pww.central import httpround

    with scratch() as tmp:
        root = Path(tmp)
        store = BlobStore(root)
        name = proto.global_blob("t", 3)
        with open(root / name, "wb") as out:
            out.truncate(64 << 30)                       # a 32B model on the wire
        strategy = types.SimpleNamespace(blob_root=root)
        config = {proto.GLOBAL_BLOB: name, proto.RUN_ID: "t", proto.ROUND: 3}
        saved = os.environ.pop("PWW_TRANSFER_RATE", None)
        try:
            # No measurement yet: 20 MiB/s. Down and up for a fit, down for an eval.
            fit = httpround._transfer_allowance(strategy, config, upload=True)
            evaluate = httpround._transfer_allowance(strategy, config, upload=False)
            assert abs(fit - 2 * 64 * 1024 / 20) < 1 and abs(evaluate - fit / 2) < 1
            # 600 s was the whole evaluation timeout: less than a fifth of the download.
            assert evaluate > 5 * 600
            # The store has seen uploads complete at 200 MiB/s: half of that is assumed.
            blobhash.dump_json(root / store_mod.STATS_FILE,
                               {"upload_rate_min": 200.0 * MIB})
            assert abs(httpround._transfer_allowance(strategy, config, upload=True)
                       - 2 * 64 * 1024 / 100) < 1
            # A 0.6B run is as it was: seconds.
            small = proto.global_blob("t", 4)
            with open(root / small, "wb") as out:
                out.truncate(1200 * MIB)
            assert httpround._transfer_allowance(
                strategy, {proto.GLOBAL_BLOB: small}, upload=True) < 30
            # No blob store in sight: no allowance, the plain timeout.
            assert httpround._transfer_allowance(
                types.SimpleNamespace(), config, upload=True) == 0.0
            os.environ["PWW_TRANSFER_RATE"] = str(64 * MIB)
            assert abs(httpround._transfer_allowance(strategy, config, upload=False)
                       - 1024) < 1
        finally:
            os.environ.pop("PWW_TRANSFER_RATE", None)
            if saved is not None:
                os.environ["PWW_TRANSFER_RATE"] = saved

        # Liveness is read off the store's files: an upload whose bytes are still
        # arriving, for a cluster that has not reported.
        assert not httpround._transferring(strategy, config, {"lumi"})
        session = store.open_upload(proto.delta_blob("t", 3, "lumi"), MIB, MIB, "b2")
        assert httpround._transferring(strategy, config, {"lumi"})
        assert not httpround._transferring(strategy, config, {"other"})
        old = time.time() - 10 * httpround.TRANSFER_PROGRESS_S
        for leaf in ("data", "journal"):
            os.utime(session.dir / leaf, (old, old))
        assert not httpround._transferring(strategy, config, {"lumi"})
        # ...or the round's model still being served.
        store.note_read(name)
        assert httpround._transferring(strategy, config, {"other"})

        # The straggler rule does not close the round on a cluster that is uploading.
        state = httpround.RoundState()
        state.open(3, "fit", {proto.ROUND: 2}, ["a", "slow"])
        ok = {"kind": "fit", "status": "ok", "num_examples": 1, "metrics": {}}
        state.submit("a", 3, ok)
        uploading_until = time.monotonic() + 1.5
        started = time.monotonic()
        state.wait_for_all(time.monotonic() + 30, still_live=lambda: ["a", "slow"],
                           straggler_factor=1.5, straggler_slack=0.1,
                           transferring=lambda outstanding: time.monotonic() < uploading_until)
        assert 1.4 < time.monotonic() - started < 6.0
        assert "slow" in state.failures

        # The client's request timeout is a constant, whatever the blob.
        assert delta_mod.CONTROL_TIMEOUT_S == 30.0


@check("a round is held open for a cluster whose upload is advancing at the deadline")
def _():
    from pww.central import httpround

    with scratch() as tmp:
        root = Path(tmp)
        store = BlobStore(root)
        name = proto.global_blob("t", 0)
        (root / name).write_bytes(b"g" * 1000)

        class Strategy:
            blob_root = root
            merge_round = 0
            target_tokens_reached = False
            fit_results = None

            def start(self):
                pass

            def configure_fit(self, server_round, manager):
                config = {proto.GLOBAL_BLOB: name, proto.RUN_ID: "t", proto.ROUND: 0}
                return [(httpround.HttpClientProxy("lumi"),
                         types.SimpleNamespace(config=config))]

            def aggregate_fit(self, server_round, results, failures):
                self.fit_results = (len(results), [str(f) for f in failures])
                self.target_tokens_reached = True
                return None, {}

            def configure_evaluate(self, server_round, manager):
                return []

        manager = httpround.HttpClientManager()
        state = httpround.RoundState()
        strategy = Strategy()
        session = store.open_upload(proto.delta_blob("t", 0, "lumi"), 4 * MIB, MIB, "b2")
        stop = threading.Event()

        def site():
            # Uploading, visibly, for three times the round timeout; then reports.
            import io

            for index in range(4):
                for _ in range(8):
                    manager.touch("lumi")
                    os.utime(session.data)
                    time.sleep(0.1)
                store.write_part(session, index, io.BytesIO(b"x" * MIB), MIB)
            state.submit("lumi", 1, {"kind": "fit", "status": "ok", "num_examples": 1,
                                     "metrics": {}})
            stop.set()

        saved = httpround.TRANSFER_EXTEND_S
        httpround.TRANSFER_EXTEND_S = 0.5
        try:
            manager.touch("lumi")
            threading.Thread(target=site, daemon=True).start()
            started = time.monotonic()
            httpround.run_rounds(strategy, manager, state, num_rounds=1,
                                 round_timeout=1.0, min_clients=1)
            waited = time.monotonic() - started
        finally:
            httpround.TRANSFER_EXTEND_S = saved
        assert stop.is_set() and waited > 3.0, waited
        assert strategy.fit_results == (1, []), strategy.fit_results


# --- compatibility --------------------------------------------------------------------


OLD_CLIENT = """
import sys, urllib.request, urllib.error
from pathlib import Path
from pww.delta import BlobClient, content_hash
url, work = sys.argv[1], Path(sys.argv[2])
client = BlobClient(url, retries=1, timeout=20, streams=4)
client.put("old.pww", work / "src.pww")
assert client.get("old.pww", work / "back.pww") == (work / "src.pww").stat().st_size
assert (work / "back.pww").read_bytes() == (work / "src.pww").read_bytes()
assert client.get("published.pww", work / "pub.pww") > 0
assert (work / "pub.pww").read_bytes() == (work / "pub-src.pww").read_bytes()
data = bytearray((work / "src.pww").read_bytes()); data[100] ^= 1
request = urllib.request.Request(url + "/blob/bad.pww", data=bytes(data), method="PUT",
                                 headers={"X-PWW-Digest": content_hash(work / "src.pww")})
try:
    urllib.request.urlopen(request, timeout=10)
    raise SystemExit("a damaged upload was accepted")
except urllib.error.HTTPError as exc:
    assert exc.code == 500, exc.code
try:
    client.get("damaged.pww", work / "damaged.pww")
    raise SystemExit("a damaged download was accepted")
except Exception as exc:
    assert "damaged" in str(exc), exc
print("old-client-ok")
"""


@check("the client of one version back works against this store, checks included")
def _():
    if not (BASELINE / "src" / "pww" / "delta.py").is_file():
        raise Skip(f"no baseline tree at {BASELINE} (set PWW_BASELINE_TREE)")
    with scratch() as tmp:
        root = Path(tmp)
        data = payload(3 * MIB + 7)
        (root / "src.pww").write_bytes(data)
        (root / "pub-src.pww").write_bytes(payload(2 * MIB, seed=4))
        with Server(root / "blobs") as server:
            store_mod.publish_blob(server.store.root, "published.pww", root / "pub-src.pww")
            # A blob whose bytes no longer match what the store recorded for it.
            store_mod.publish_blob(server.store.root, "damaged.pww", root / "pub-src.pww")
            blob = server.store.path("damaged.pww")
            os.unlink(blob)
            shutil.copyfile(root / "pub-src.pww", blob)
            stat = (root / "pub-src.pww").stat()
            with open(blob, "r+b") as handle:
                handle.seek(4000)
                handle.write(b"\x00\xff\x00\xff")
            os.utime(blob, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            env = dict(os.environ, PYTHONPATH=str(BASELINE / "src"))
            done = subprocess.run(
                [sys.executable, "-c", OLD_CLIENT, server.url, str(root)], env=env,
                capture_output=True, text=True, timeout=50)
            assert "old-client-ok" in done.stdout, (done.stdout[-300:], done.stderr[-600:])
            assert server.store.path("old.pww").read_bytes() == data
            # What the old client uploaded has both digests, for either kind of reader.
            status, headers, _ = raw(server.url, "HEAD", "/blob/old.pww")
            assert headers["X-PWW-Digest"] == blobhash.flat_hash(root / "src.pww")
            assert headers["X-PWW-Tree-Digest"] == blobhash.manifest_of(root / "src.pww").digest


@check("this client works against the store of one version back, checks included")
def _():
    if not (BASELINE / "src" / "pww" / "central" / "blobstore.py").is_file():
        raise Skip(f"no baseline tree at {BASELINE} (set PWW_BASELINE_TREE)")
    with scratch() as tmp:
        root = Path(tmp)
        data = payload(3 * MIB + 7)
        (root / "src.pww").write_bytes(data)
        server = ServerProcess(root / "blobs", tree=BASELINE).start()
        try:
            client = BlobClient(server.url, retries=1, timeout=20, streams=4)
            assert client._store_protocol() == 1
            assert client.put("d.pww", root / "src.pww") == len(data)
            assert (root / "blobs" / "d.pww").read_bytes() == data
            assert client.get("d.pww", root / "back.pww") == len(data)
            assert (root / "back.pww").read_bytes() == data
            # The old store vouches with its single-pass digest; damage is still seen.
            blob = root / "blobs" / "d.pww"
            stat = blob.stat()
            damaged = bytearray(data)
            damaged[500] ^= 0x04
            blob.write_bytes(bytes(damaged))
            os.utime(blob, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            try:
                client.get("d.pww", root / "bad.pww")
                raise AssertionError("a damaged download from an old store was accepted")
            except BlobTransportError as exc:
                assert "damaged" in str(exc), exc
            assert not (root / "bad.pww").exists()
        finally:
            server.kill()


@check("a store that sends less than it promised is not believed")
def _():
    import http.server
    import socketserver

    class Truncating(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "1000")
            self.end_headers()
            self.wfile.write(b"short-body")

    class Reusable(socketserver.TCPServer):
        allow_reuse_address = True

    server = Reusable(("127.0.0.1", free_port()), Truncating)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with scratch() as tmp:
            client = BlobClient(f"http://127.0.0.1:{server.server_address[1]}",
                                retries=1, timeout=5)
            target = Path(tmp) / "global.pww"
            try:
                client.get("global.pww", target)
                raise AssertionError("a truncated download was accepted")
            except BlobTransportError:
                pass
            assert not target.exists() and not list(Path(tmp).iterdir())
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


if __name__ == "__main__":
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed"
          + (f", {len(SKIPPED)} skipped" if SKIPPED else ""))
    sys.exit(1 if FAILED else 0)
