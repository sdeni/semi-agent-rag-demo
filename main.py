from __future__ import annotations

from notes_demo import create_app, get_settings


def main() -> None:
    settings = get_settings()
    if not settings.mistral_api_key:
        raise RuntimeError("MISTRAL_API_KEY is not set. Put it in your .env file.")

    app = create_app(settings)
    # Use debug=False to avoid the reloader spawning extra processes during demos.
    app.run(debug=False, port=settings.port)


if __name__ == "__main__":
    main()
