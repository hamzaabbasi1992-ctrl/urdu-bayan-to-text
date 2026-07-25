from app.core.atomic_file import read_bytes_with_retry, write_bytes_atomic


def test_round_trip(tmp_path):
    path = tmp_path / "data.bin"
    write_bytes_atomic(path, b"hello world")
    assert read_bytes_with_retry(path) == b"hello world"


def test_overwrite_replaces_content(tmp_path):
    path = tmp_path / "data.bin"
    write_bytes_atomic(path, b"first")
    write_bytes_atomic(path, b"second")
    assert read_bytes_with_retry(path) == b"second"


def test_write_leaves_no_temp_file_behind(tmp_path):
    path = tmp_path / "data.bin"
    write_bytes_atomic(path, b"hello")
    remaining = list(tmp_path.iterdir())
    assert remaining == [path]


def test_read_retries_past_a_transient_permission_error(tmp_path, monkeypatch):
    path = tmp_path / "data.bin"
    path.write_bytes(b"real content")

    calls = {"count": 0}
    real_read_bytes = type(path).read_bytes

    def flaky_read_bytes(self):
        calls["count"] += 1
        if calls["count"] < 3:
            raise PermissionError("simulated transient Windows lock")
        return real_read_bytes(self)

    monkeypatch.setattr("pathlib.Path.read_bytes", flaky_read_bytes)
    monkeypatch.setattr("time.sleep", lambda _: None)  # don't actually wait in the test

    assert read_bytes_with_retry(path) == b"real content"
    assert calls["count"] == 3
