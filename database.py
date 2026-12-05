import sqlite3
import os
from datetime import datetime
import pandas as pd

DB_PATH = "smarthse.db"

def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    os.makedirs("evidence/original", exist_ok=True)
    os.makedirs("evidence/annotated", exist_ok=True)
    os.makedirs("evidence/appeals", exist_ok=True)

    conn = get_connection()
    c = conn.cursor()

    c.execute("""
        CREATE TABLE IF NOT EXISTS inspections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            source_type TEXT NOT NULL,
            site_id TEXT NOT NULL,
            camera_id TEXT NOT NULL,
            total_workers INTEGER NOT NULL,
            compliant_workers INTEGER NOT NULL,
            violation_count INTEGER NOT NULL
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS violations (
            violation_id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            site_id TEXT NOT NULL,
            camera_id TEXT NOT NULL,
            source_type TEXT NOT NULL,
            violation_type TEXT NOT NULL,
            confidence REAL NOT NULL,
            is_low_confidence INTEGER NOT NULL,
            all_detections TEXT NOT NULL,
            original_img_path TEXT NOT NULL,
            annotated_img_path TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'Pending Verification',
            worker_name TEXT,
            worker_id TEXT,
            appeal_reason TEXT,
            appeal_evidence_path TEXT,
            appeal_submitted_at TEXT,
            officer_notes TEXT,
            reviewed_by TEXT,
            reviewed_at TEXT
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS review_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            violation_id TEXT NOT NULL,
            action_timestamp TEXT NOT NULL,
            actor TEXT NOT NULL,
            action TEXT NOT NULL,
            notes TEXT,
            FOREIGN KEY (violation_id) REFERENCES violations(violation_id)
        )
    """)

    conn.commit()
    conn.close()

def log_inspection(source_type, site_id, camera_id, total_workers, compliant_workers, violation_count):
    conn = get_connection()
    c = conn.cursor()
    c.execute("""
        INSERT INTO inspections (timestamp, source_type, site_id, camera_id, total_workers, compliant_workers, violation_count)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        source_type, site_id, camera_id,
        total_workers, compliant_workers, violation_count
    ))
    conn.commit()
    conn.close()

def create_violation_record(
    violation_id, site_id, camera_id, source_type,
    violation_type, confidence, is_low_confidence,
    all_detections, original_img_path, annotated_img_path
):
    conn = get_connection()
    c = conn.cursor()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute("""
        INSERT INTO violations (
            violation_id, timestamp, site_id, camera_id, source_type,
            violation_type, confidence, is_low_confidence, all_detections,
            original_img_path, annotated_img_path, status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'Pending Verification')
    """, (
        violation_id, now, site_id, camera_id, source_type,
        violation_type, round(float(confidence), 4), int(is_low_confidence),
        all_detections, original_img_path, annotated_img_path
    ))
    c.execute("""
        INSERT INTO review_history (violation_id, action_timestamp, actor, action, notes)
        VALUES (?, ?, 'SmartHSE AI Agent', 'Violation Flagged (Pending Verification)', ?)
    """, (violation_id, now, f"Detected {violation_type} at {confidence*100:.1f}% confidence."))
    conn.commit()
    conn.close()

def submit_worker_appeal(violation_id, worker_name, worker_id, appeal_reason, appeal_evidence_path=None):
    conn = get_connection()
    c = conn.cursor()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute("""
        UPDATE violations
        SET status = 'Under Appeal Review',
            worker_name = ?,
            worker_id = ?,
            appeal_reason = ?,
            appeal_evidence_path = COALESCE(?, appeal_evidence_path),
            appeal_submitted_at = ?
        WHERE violation_id = ?
    """, (worker_name, worker_id, appeal_reason, appeal_evidence_path, now, violation_id))
    c.execute("""
        INSERT INTO review_history (violation_id, action_timestamp, actor, action, notes)
        VALUES (?, ?, ?, 'Worker Objection Submitted', ?)
    """, (violation_id, now, f"Worker: {worker_name} ({worker_id})", appeal_reason))
    conn.commit()
    conn.close()

def process_officer_decision(violation_id, decision, officer_name, notes):
    conn = get_connection()
    c = conn.cursor()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute("""
        UPDATE violations
        SET status = ?,
            officer_notes = ?,
            reviewed_by = ?,
            reviewed_at = ?
        WHERE violation_id = ?
    """, (decision, notes, officer_name, now, violation_id))
    c.execute("""
        INSERT INTO review_history (violation_id, action_timestamp, actor, action, notes)
        VALUES (?, ?, ?, ?, ?)
    """, (violation_id, now, f"HSE Officer: {officer_name}", decision, notes))
    conn.commit()
    conn.close()

def get_violations_df():
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM violations ORDER BY timestamp DESC", conn)
    conn.close()
    return df

def get_inspections_df():
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM inspections ORDER BY timestamp DESC", conn)
    conn.close()
    return df

def get_review_history(violation_id):
    conn = get_connection()
    df = pd.read_sql_query(
        "SELECT action_timestamp, actor, action, notes FROM review_history WHERE violation_id = ? ORDER BY id ASC",
        conn, params=(violation_id,)
    )
    conn.close()
    return df
