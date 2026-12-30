"""Provider outcomes must be observable before worker or root log setup."""
import logging


def _exclude_apple_device_urls(record):
    # HTTPX logs the full URL at INFO. Its Apple device path contains the
    # push token. Keep HTTPX's other logs and never print this URL.
    return ".push.apple.com/3/device/" not in record.getMessage().lower()


logging.getLogger("httpx").addFilter(_exclude_apple_device_urls)


def delivery_logger(name):
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s:%(name)s:%(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger
