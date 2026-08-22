"""
=========================================================
Egg Quality Assessment System
Database Manager
=========================================================
"""

import sqlite3
from datetime import datetime

from config import DATABASE_FILE


class Database:
    """SQLite Database Manager"""

    def __init__(self):

        DATABASE_FILE.parent.mkdir(parents=True, exist_ok=True)

        self.conn = sqlite3.connect(
            DATABASE_FILE,
            check_same_thread=False
        )

        self.conn.row_factory = sqlite3.Row

        self.cursor = self.conn.cursor()

        # Enable Foreign Keys
        self.cursor.execute("PRAGMA foreign_keys = ON")

        self.create_tables()

    # =====================================================
    # CREATE TABLES
    # =====================================================

    def create_tables(self):

        # ---------------- USERS ---------------- #

        self.cursor.execute("""
        CREATE TABLE IF NOT EXISTS users(

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            username TEXT UNIQUE NOT NULL,

            password TEXT NOT NULL,

            full_name TEXT,

            role TEXT NOT NULL DEFAULT 'user',

            created_at TEXT NOT NULL

        )
        """)

        # --------------- PREDICTIONS ------------ #

        self.cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions(

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            user_id INTEGER NOT NULL,

            image_name TEXT NOT NULL,

            prediction TEXT NOT NULL,

            confidence REAL NOT NULL,

            detector_confidence REAL,

            image_path TEXT,

            created_at TEXT NOT NULL,

            FOREIGN KEY(user_id)
            REFERENCES users(id)
            ON DELETE CASCADE

        )
        """)

        self.conn.commit()

    # =====================================================
    # USERS
    # =====================================================

    def add_user(
        self,
        username,
        password,
        full_name="",
        role="user"
    ):

        try:

            self.cursor.execute(
                """
                INSERT INTO users(

                    username,
                    password,
                    full_name,
                    role,
                    created_at

                )

                VALUES(?,?,?,?,?)

                """,
                (
                    username,
                    password,
                    full_name,
                    role,
                    datetime.now().isoformat()
                )
            )

            self.conn.commit()

            return True

        except sqlite3.IntegrityError:

            return False

    # -----------------------------------------------------

    def get_user(self, username):

        self.cursor.execute(
            """
            SELECT *

            FROM users

            WHERE username = ?

            """,
            (username,)
        )

        return self.cursor.fetchone()

    # -----------------------------------------------------

    def get_user_by_id(self, user_id):

        self.cursor.execute(
            """
            SELECT *

            FROM users

            WHERE id = ?

            """,
            (user_id,)
        )

        return self.cursor.fetchone()

    # -----------------------------------------------------

    def total_users(self):

        self.cursor.execute(
            "SELECT COUNT(*) FROM users"
        )

        return self.cursor.fetchone()[0]

    # =====================================================
    # PREDICTIONS
    # =====================================================

    def save_prediction(
        self,
        user_id,
        image_name,
        prediction,
        confidence,
        detector_confidence,
        image_path
    ):

        self.cursor.execute(
            """
            INSERT INTO predictions(

                user_id,

                image_name,

                prediction,

                confidence,

                detector_confidence,

                image_path,

                created_at

            )

            VALUES(?,?,?,?,?,?,?)

            """,
            (
                user_id,
                image_name,
                prediction,
                confidence,
                detector_confidence,
                image_path,
                datetime.now().isoformat()
            )
        )

        self.conn.commit()

        return True

    # -----------------------------------------------------

    def get_predictions(self):

        self.cursor.execute(
            """
            SELECT

                predictions.id,

                users.username,

                predictions.user_id,

                predictions.image_name,

                predictions.prediction,

                predictions.confidence,

                predictions.detector_confidence,

                predictions.image_path,

                predictions.created_at

            FROM predictions

            LEFT JOIN users

            ON users.id = predictions.user_id

            ORDER BY predictions.created_at DESC

            """
        )

        return self.cursor.fetchall()

    # -----------------------------------------------------

    def get_prediction(self, prediction_id):

        self.cursor.execute(
            """
            SELECT *

            FROM predictions

            WHERE id = ?

            """,
            (prediction_id,)
        )

        return self.cursor.fetchone()

    # -----------------------------------------------------

    def delete_prediction(self, prediction_id):

        self.cursor.execute(
            """
            DELETE FROM predictions

            WHERE id = ?

            """,
            (prediction_id,)
        )

        self.conn.commit()

        return True

    # -----------------------------------------------------

    def total_predictions(self):

        self.cursor.execute(
            """
            SELECT COUNT(*)

            FROM predictions
            """
        )

        return self.cursor.fetchone()[0]

    # -----------------------------------------------------

    def fertile_count(self):

        self.cursor.execute(
            """
            SELECT COUNT(*)

            FROM predictions

            WHERE prediction='Fertile'
            """
        )

        return self.cursor.fetchone()[0]

    # -----------------------------------------------------

    def infertile_count(self):

        self.cursor.execute(
            """
            SELECT COUNT(*)

            FROM predictions

            WHERE prediction='Infertile'
            """
        )

        return self.cursor.fetchone()[0]

    # -----------------------------------------------------

    def dead_count(self):

        self.cursor.execute(
            """
            SELECT COUNT(*)

            FROM predictions

            WHERE prediction='Dead-in-Shell'
            """
        )

        return self.cursor.fetchone()[0]

        # -----------------------------------------------------
    # DASHBOARD STATISTICS
    # -----------------------------------------------------

    def recent_predictions(self, limit=5):
        """
        Return the most recent predictions.
        """

        self.cursor.execute(
            """
            SELECT

                predictions.id,

                users.username,

                predictions.user_id,

                predictions.image_name,

                predictions.prediction,

                predictions.confidence,

                predictions.detector_confidence,

                predictions.image_path,

                predictions.created_at

            FROM predictions

            LEFT JOIN users

            ON users.id = predictions.user_id

            ORDER BY predictions.created_at DESC

            LIMIT ?
            """,
            (limit,)
        )

        return self.cursor.fetchall()

    # -----------------------------------------------------

    def prediction_statistics(self):
        """
        Returns the number of predictions for each class.
        """

        self.cursor.execute(
            """
            SELECT

                prediction,

                COUNT(*) AS total

            FROM predictions

            GROUP BY prediction
            """
        )

        return self.cursor.fetchall()

    # -----------------------------------------------------

    def monthly_statistics(self):
        """
        Returns monthly prediction totals.
        """

        self.cursor.execute(
            """
            SELECT

                substr(created_at,1,7) AS month,

                COUNT(*) AS total

            FROM predictions

            GROUP BY month

            ORDER BY month
            """
        )

        return self.cursor.fetchall()

    # -----------------------------------------------------

    def average_confidence(self):
        """
        Returns average AI confidence.
        """

        self.cursor.execute(
            """
            SELECT AVG(confidence)

            FROM predictions
            """
        )

        result = self.cursor.fetchone()[0]

        if result is None:
            return 0

        return round(result, 2)

    # -----------------------------------------------------

    def highest_confidence(self):
        """
        Returns highest confidence.
        """

        self.cursor.execute(
            """
            SELECT MAX(confidence)

            FROM predictions
            """
        )

        result = self.cursor.fetchone()[0]

        if result is None:
            return 0

        return round(result, 2)

    # -----------------------------------------------------

    def lowest_confidence(self):
        """
        Returns lowest confidence.
        """

        self.cursor.execute(
            """
            SELECT MIN(confidence)

            FROM predictions
            """
        )

        result = self.cursor.fetchone()[0]

        if result is None:
            return 0

        return round(result, 2)

    # -----------------------------------------------------

    def latest_prediction(self):
        """
        Returns the latest prediction.
        """

        self.cursor.execute(
            """
            SELECT

                predictions.*,

                users.username

            FROM predictions

            LEFT JOIN users

            ON users.id = predictions.user_id

            ORDER BY predictions.created_at DESC

            LIMIT 1
            """
        )

        return self.cursor.fetchone()

    # -----------------------------------------------------

    def user_prediction_count(self, user_id):
        """
        Returns total predictions made by one user.
        """

        self.cursor.execute(
            """
            SELECT COUNT(*)

            FROM predictions

            WHERE user_id = ?
            """,
            (user_id,)
        )

        return self.cursor.fetchone()[0]

    # -----------------------------------------------------

    def user_average_confidence(self, user_id):
        """
        Returns a user's average confidence.
        """

        self.cursor.execute(
            """
            SELECT AVG(confidence)

            FROM predictions

            WHERE user_id = ?
            """,
            (user_id,)
        )

        result = self.cursor.fetchone()[0]

        if result is None:
            return 0

        return round(result, 2)
    # =====================================================
    # CLOSE DATABASE
    # =====================================================

    def close(self):

        self.conn.close()