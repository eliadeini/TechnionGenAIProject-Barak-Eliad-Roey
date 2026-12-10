"""The SMS recruiting chatbot.

Chroma needs SQLite 3.35 or newer, and the calendar search uses unixepoch() (SQLite 3.38). Python on Streamlit
Community Cloud (Debian 11) can come with an older SQLite: there `sqlite3` becomes pysqlite3-binary, which brings its
own (requirements.txt installs it on Linux). It is done here because every module of the app is imported after this
file. With a new enough SQLite (Windows, and most computers) nothing changes."""
import sqlite3
import sys

if sqlite3.sqlite_version_info < (3, 38, 0):
    try:
        import pysqlite3
    except ImportError:   # not installed: Chroma's own error says what is missing
        pass
    else:
        sys.modules["sqlite3"] = pysqlite3
        sys.modules["sqlite3.dbapi2"] = pysqlite3.dbapi2
