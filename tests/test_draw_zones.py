from tools.draw_zones import scale_for


def test_scale_fits_screen_and_never_upscales():
    assert scale_for(1920, 1080) == 1280 / 1920          # fits 1280 wide
    assert scale_for(640, 360) == 1.0                    # small video not enlarged
    s = scale_for(1920, 1080, 1280, 600)
    assert 1080 * s <= 600 + 1e-6
