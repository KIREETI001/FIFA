import wc_oracle

def test_package_imports_and_has_version():
    assert isinstance(wc_oracle.__version__, str)
    assert wc_oracle.__version__
