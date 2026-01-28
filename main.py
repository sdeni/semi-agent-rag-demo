from __future__ import annotations

from notes_demo import create_app, get_settings

import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('app.log'),
        logging.StreamHandler()  # This keeps console output too
    ]
)
logger = logging.getLogger(__name__)

def main() -> None:
    x = 10
    logger.info("Starting application... %s", x)

    settings = get_settings()
    if not settings.mistral_api_key:
        raise RuntimeError("MISTRAL_API_KEY is not set. Put it in your .env file.")

    app = create_app(settings)
    # Use debug=False to avoid the reloader spawning extra processes during demos.
    app.run(debug=False, port=settings.port)

    logger.info("Application stopped.")


if __name__ == "__main__":
    main()
