"""Ленивая загрузка исследовательского профиля."""
def load_detector(domain):
    from analysis_service import cached_model
    from Этап_4.network import cpu_settings
    if domain == "JPEG":
        from . import jpeg9 as detector
    elif domain == "RGB":
        from . import rgb9 as detector
    else:
        raise ValueError("Неизвестный формат")
    cpu_settings()
    model, _ = cached_model(detector.PATH, detector._decode, detector.SHA256, named=True)
    return detector.predict, model
