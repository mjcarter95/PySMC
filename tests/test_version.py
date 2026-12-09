import pysmc


def test_version_matches_metadata():
    from importlib.metadata import version

    assert pysmc.__version__ == version("pysmc")
