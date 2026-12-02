# Copyright (c) OpenMMLab. All rights reserved.
import pytest


@pytest.fixture(autouse=True)
def init_test():
    # init default scope
    mmocr_utils = pytest.importorskip(
        'mmocr.utils', reason='mmocr is not installed')
    mmocr_utils.register_all_modules(True)
